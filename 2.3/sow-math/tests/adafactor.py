#!/usr/bin/env python3
"""opt=adafactor at the level of a whole run: what it prices, what it refuses, what it restores.

gradcheck [adaf] decides whether the ENGINE's arithmetic is the rule in adafactor.h. This file decides
whether the RUN is: five things a loss curve cannot tell you.

  [file]    `<checkpoint>.afd` walks end to end, its payload is exactly the `B of state/rank` the
            engine printed, and that number is the same one scripts/memmodel.py and
            train.cu::adafactor_state_bytes() compute from the shapes. Three copies of one rule — the
            .afd's own item list is the ground truth, because it is what the run actually allocated.
  [rule]    which items the file says are factored matches 128 on BOTH dims, so [file] cannot pass on
            a model where every tensor happens to be big.
  [refuse]  grad_stream=1 with opt=adafactor (the col factor is a cross-row sum, so no slice can
            finish an update inside backward) and int8_master=1 at world=2, both before any CUDA call.
  [resume]  the factors come back — every item, from the file, at the step the checkpoint is from; a
            SPLIT run equals the unbroken one within the run-to-run floor; deleting the .afd is a
            different trajectory and must NOT hide inside that floor; and a .afd from the wrong step
            is refused with rc=2 rather than silently restarting the moments at zero.
  [smoke]   loss falls on the int8+SR rung this optimizer exists for, with no NaN in it.

Comparisons key on `<out_dir>/train_log.csv` (six decimals) and not on stdout, for the reason
tests/muon_resume.py records: fp32 reduction order already puts two identical resumes ~3e-4 apart and
four-decimal printing turns that into noise. Every run gets a WIPED out_dir, because a resumed run
appends to its csv. The floor is MEASURED, from two resumed runs that differ by nothing but the
directory they wrote into, and every bar below is written against that number.

Run: python3 tests/adafactor.py [n_layer n_embd ctx]
"""
import os
import re
import shutil
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import memmodel

BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")
POS = [a for a in sys.argv[1:] if "=" not in a]
L, D, CTX = (int(x) for x in (POS[:3] if len(POS) >= 3 else ("2", "256", "64")))
V = 1024
SPLIT, TOTAL = 5, 20          # 15 steps after the resume: enough horizon for two estimators to part ways

BASE = ["n_layer=%d" % L, "n_embd=%d" % D, "head_size=64", "vocab_size=%d" % V, "ctx_len=%d" % CTX,
        "micro_bsz=2", "accum=1", "seed=11", "opt=adafactor"]

fails = 0


def wipe(rel_dir):
    """Wipe a run's out_dir before starting it, so a resumed run cannot be compared against the
    leftovers of the previous one. `rel_dir` is relative to ROOT and the refusal arms pass "": that
    resolved to ROOT itself on 07/11 and deleted the working tree. No empty path, nothing outside
    ROOT, nothing that is ROOT."""
    if not rel_dir:
        return
    root = os.path.realpath(ROOT)
    p = os.path.realpath(os.path.join(root, rel_dir))
    assert p != root and p.startswith(root + os.sep), rel_dir
    shutil.rmtree(p, ignore_errors=True)


def run(out_dir, extra, base=None, expect_fail=False, cfg=None):
    cfg = cfg or BASE
    wipe(out_dir)
    cmd = [BIN] + list(cfg) + list(extra)
    if not expect_fail:
        cmd += ["out_dir=" + out_dir]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if (p.returncode == 0) == expect_fail:
        sys.exit("sow_train %s %s: rc=%d\n%s\n%s" % (cfg, extra, p.returncode,
                                                     p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout + p.stderr


def ok(name, cond, detail):
    global fails
    print("[%s] %s %s" % (name, "ok  " if cond else "FAIL", detail))
    if not cond:
        fails += 1


def curve(d):
    """{step: loss} from a run's train_log.csv, keyed by ABSOLUTE step."""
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
    s = max(keys, key=lambda k: abs(a[k] - b[k]) / abs(a[k]))
    return abs(a[s] - b[s]) / abs(a[s]), s


def parse_afd(path):
    """({name: (rows, cols, factored, off, len, payload)}, meta). Walks the WHOLE file, so a truncated
    or padded one raises instead of passing. Layout (adafactor.cu::save_state, ver 1):
        "SADF" | i32 ver | i32 world | i32 rank | i64 t | i64 step | i64 tokens | i32 cnt
      | { i32 nlen | name | i64 rows | i64 cols | i32 fac | i64 off | i64 len
          | f32[rows if fac else len] | f32[cols if fac] } * cnt"""
    blob = open(path, "rb").read()
    if blob[:4] != b"SADF":
        raise ValueError("%s is not a .afd (magic %r)" % (path, blob[:4]))
    o = 4
    ver, world, rank = struct.unpack_from("<iii", blob, o); o += 12
    if ver != 1:
        raise ValueError("%s: unknown SADF version %d" % (path, ver))
    t, step, tokens = struct.unpack_from("<qqq", blob, o); o += 24
    cnt, = struct.unpack_from("<i", blob, o); o += 4
    items, payload = {}, 0
    for _ in range(cnt):
        nl, = struct.unpack_from("<i", blob, o); o += 4
        name = blob[o:o + nl].decode(); o += nl
        rows, cols = struct.unpack_from("<qq", blob, o); o += 16
        fac, = struct.unpack_from("<i", blob, o); o += 4
        off, ln = struct.unpack_from("<qq", blob, o); o += 16
        na = rows if fac else ln
        nb = 4 * na + (4 * cols if fac else 0)
        items[name] = (rows, cols, bool(fac), off, ln, blob[o:o + nb])
        o += nb; payload += nb
    if o != len(blob):
        raise ValueError("%s: walked %d of %d bytes" % (path, o, len(blob)))
    return items, dict(ver=ver, world=world, rank=rank, t=t, step=step, tokens=tokens, cnt=cnt,
                       payload=payload, size=len(blob))


# ---- [file] + [rule] ---------------------------------------------------------
# The run that owns every number below: one checkpoint, its .afd, and the [opt] line of the same run.
out = run("out_af_save", ["steps=%d" % SPLIT, "save_every=%d" % SPLIT])
m = re.search(r"Adafactor: (\d+)/(\d+) items stepped here, (\d+) factored at rows\+cols => "
              r"([\d ,']+?) B of\s+state/rank", out)
if not m:
    sys.exit("no [opt] Adafactor line:\n" + out[-2000:])
owned, n_items, n_fac = int(m.group(1)), int(m.group(2)), int(m.group(3))
st_bytes = int(re.sub(r"[ ,']", "", m.group(4)))
afd = os.path.join(ROOT, "out_af_save", "ckpt_last.pt.afd")
if not os.path.exists(afd):
    sys.exit("no ckpt_last.pt.afd beside the checkpoint -- adafactor state was never written, which "
             "makes every check below vacuous")
items, meta = parse_afd(afd)
ok("file", meta["payload"] == st_bytes,
   "%s = %d B file, %d B of payload = the engine's %d B of state/rank (%d items, %d of them factored)"
   % (os.path.basename(afd), meta["size"], meta["payload"], st_bytes, meta["cnt"], n_fac))
ok("file", (meta["world"], meta["rank"], meta["cnt"]) == (1, 0, n_items),
   "header says world=%d rank=%d cnt=%d and adaf_step=%d at checkpoint step %d"
   % (meta["world"], meta["rank"], meta["cnt"], meta["t"], meta["step"]))
hand = memmodel.adafactor_bytes(L, D, V)
ok("file", hand == st_bytes,
   "memmodel.adafactor_bytes(%d,%d,%d) = %d vs the run's %d -- the same arithmetic in three languages "
   "(train.cu prices it too, in plan_peak [mirror])" % (L, D, V, hand, st_bytes))
# Which tensors the file says are factored, judged from the file's OWN shapes: the run is only as
# cheap as the rule allows, and a model where everything is big would prove nothing.
want = lambda r, c: r >= 128 and c >= 128
bad = [n for n, (r, c, f, _, _, _) in items.items() if f != want(r, c)]
big = sum(1 for (r, c, f, _, _, _) in items.values() if f and r * c >= 4 * (r + c))
ok("rule", not bad and n_fac == sum(1 for v in items.values() if v[2]) and big > 0,
   "%d/%d items agree with ADAF_MIN_FACTOR_DIM=128 on both dims, %d of them matrices where (rows+cols) "
   "is really the cheaper of the two%s" % (len(items) - len(bad), len(items), big,
                                           "" if not bad else " -- off rule: %s" % bad[:4]))
whole = sum(4 * v[1] + 4 * v[0] if v[2] else 4 * v[4] for v in items.values())
fuller = sum(4 * v[0] * v[1] if v[2] else 4 * v[4] for v in items.values())
ok("rule", whole < fuller, "this shape pays %d B of state against %d B if nothing were factored "
   "(-%d B, the term the ladder's `s` is made of)" % (whole, fuller, fuller - whole))

# ---- [refuse] ----------------------------------------------------------------
# No plan=1 on any of these: the refusals are before the fork and before the first CUDA call, so they
# cost nothing, and --plan must stay able to price the rung.
out = run("", ["grad_stream=1", "int8_master=1", "opt=adafactor"], cfg=BASE + ["steps=1"],
          expect_fail=True)
ok("refuse", "nu_c là tổng theo HÀNG" in out,
   "grad_stream=1 + opt=adafactor is refused (rc=2): %s"
   % next((l for l in out.splitlines() if "grad_stream" in l), "no refusal line")[:120])
out = run("", ["int8_master=1", "opt=adafactor", "world=2"], cfg=BASE + ["steps=1"], expect_fail=True)
ok("refuse", "world>1" in out,
   "int8_master=1 + opt=adafactor at world=2 is refused before the fork: the DP weight exchange has no "
   "int8 payload to send")
out = run("out_af_plan", ["plan=1"])
mm = re.search(r"weight\+grad\+state\s+[\d.]+\s+\[([\d.]+) \+ ([\d.]+) \+ ([\d.]+) B/param", out)
P = memmodel.params(L, C=D, V=V)
ok("refuse", mm and abs(float(mm.group(3)) - st_bytes / P) < 0.005,
   "--plan still PRICES the rung instead of refusing it: its `s` term says %s B/param against the "
   "running allocation %d B / %d params = %.4f (train.cu, memmodel.py and a live .afd are three copies "
   "of one rule)" % (mm.group(3) if mm else "?", st_bytes, P, st_bytes / P))

# ---- [resume] ----------------------------------------------------------------
ck = os.path.join(ROOT, "out_af_save", "ckpt_last.pt")
RES = ["steps=%d" % (TOTAL - SPLIT), "resume=out_af_save/ckpt_last.pt"]
out_a = run("out_af_res_a", RES)
out_b = run("out_af_res_b", RES)
a, b = curve("out_af_res_a"), curve("out_af_res_b")
keys = sorted((set(a) & set(b)) - {SPLIT})
floor, at = worst(a, b, keys)
n = re.search(r"adafactor factors (\d+)/(\d+)", out_a)
ok("resume", n and n.group(1) == n.group(2) == str(owned),
   "the resumed run restored %s of %d items it steps, adaf_step=%s"
   % (n.group(1) if n else "?", owned, (re.search(r"adaf_step=(\d+)", out_a) or [None, "?"])[1]))
ok("resume", meta["step"] == SPLIT and "adaf_step=%d" % SPLIT in out_a,
   "the file's own step counter came back: header %d, run resumed at %d" % (meta["step"], SPLIT))

out_u = run("out_af_full", ["steps=%d" % TOTAL])
u = curve("out_af_full")
shared = sorted(set(a) & set(u))
d_split, at_s = worst(a, u, shared)
ok("resume", d_split <= 4 * floor,
   "split run vs unbroken: worst %.2e = %.1fx the floor (%.2e at step %d, the floor is two resumed runs "
   "that differ by nothing but their out_dir) -- checkpoint + .afd + sampler position is a complete "
   "description of training state" % (d_split, d_split / max(floor, 1e-30), floor, at))

# The mechanism, not a curve: with the .afd gone the same checkpoint must train DIFFERENTLY, because
# the factors start at zero again. If that difference sat inside the floor, the gate would be reading
# a number that a missing file cannot change.
shutil.copy(afd, afd + ".keep")
os.remove(afd)
out_n = run("out_af_nofile", RES)
nf = curve("out_af_nofile")
shared = sorted(nf)
d_nofile, at_n = worst(a, nf, shared)
ok("resume", "start fresh" in out_n, "the run says it: %s"
   % next((l for l in out_n.splitlines() if "start fresh" in l), "no line")[:100])
ok("resume", d_nofile > 4 * floor,
   "resuming WITHOUT the .afd diverges %.2e = %.0fx the floor (at step %d) against the split-vs-whole "
   "%.2e -- so the .afd is read and used, not written and ignored"
   % (d_nofile, d_nofile / max(floor, 1e-30), at_n, d_split))
shutil.move(afd + ".keep", afd)

# A mid-save kill leaves ckpt_last.pt from step N and the .afd from step N-1: the pair is refused.
bad_dir = "out_af_mismatch"
wipe(bad_dir)
shutil.copytree("out_af_save", bad_dir)
# rewrite the .afd's step field alone (a byte-level mismatch, nothing else changes)
data = bytearray(open(os.path.join(ROOT, bad_dir, "ckpt_last.pt.afd"), "rb").read())
struct.pack_into("<q", data, 24, meta["step"] + 1)   # "SADF"|ver|world|rank|t are 24 bytes
open(os.path.join(ROOT, bad_dir, "ckpt_last.pt.afd"), "wb").write(bytes(data))
p = subprocess.run([BIN] + BASE + ["steps=%d" % (TOTAL - SPLIT), "resume=%s/ckpt_last.pt" % bad_dir],
                   cwd=ROOT, capture_output=True, text=True)
ok("resume", p.returncode == 2 and "inconsistent pair" in p.stderr,
   "a .afd whose step does not match its checkpoint is refused rc=%d: %s"
   % (p.returncode, next((l for l in (p.stdout + p.stderr).splitlines()
                         if "inconsistent" in l), "no line")[:110]))
wipe(bad_dir)

# ---- [smoke] -----------------------------------------------------------------
# Not a quality gate — G3 (500 questions, PLAN 12.5) is that. This is only the claim that the rung
# RUNS: int8 masters + dither + factored moments, the exact combination P3's 13B training run is.
out = run("out_af_smoke", ["int8_master=1", "bitnet=1", "steps=60", "save_every=1000"])
ls = [v for k, v in sorted(curve("out_af_smoke").items())]
ok("smoke", len(ls) >= 30 and ls[-1] < ls[0] - 0.2 and all(x == x and abs(x) < 1e4 for x in ls),
   "loss %.4f -> %.4f over %d steps (int8+dither+factored), no NaN and no blow-up; first 10-step mean "
   "%.4f vs last 10-step mean %.4f"
   % (ls[0], ls[-1], len(ls), sum(ls[:10]) / 10, sum(ls[-10:]) / 10))
if "Adafactor" in out:
    line = next(l for l in out.splitlines() if "Adafactor" in l)
    ok("smoke", "B/param" in line, "the run says what it is paying: %s" % line.split("=>")[-1].strip()[:88])

print("==== ADAFACTOR %s (%d failing checks) ====" % ("FAIL" if fails else "ALL GREEN", fails))
sys.exit(1 if fails else 0)
