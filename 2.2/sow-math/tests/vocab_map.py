#!/usr/bin/env python3
"""vocab_map — 2.1's vocabulary compaction inside the engine, judged where it can be judged exactly.

The port is a hand-written ZIP + DEFLATE + .npy reader (src/vocab.cu), an id renumbering in the
sampler (src/data.cu) and a provenance record beside every checkpoint (`<ckpt>.vmap`, src/train.cu).
Three separate things can be wrong, and only one of them shows up as a bad loss:

  [parse]  A decoder that mis-decodes half a table still produces a full-length `fwd`, so "it loaded"
           proves nothing. Every entry of every map is diffed against numpy — a FNV over ALL 65536
           elements of `fwd` and all of `inv`, not a length check — on the deployed 2.1 map and on
           four synthetic ones that pick the block types the format allows (dynamic multi-block,
           stored, long-match) plus prefix mode. A flipped byte has to be refused, not decoded.
  [remap]  The ids the engine feeds the model, compared BYTE-FOR-BYTE against a corpus numpy
           renumbered itself. This is the exact half of the test: `dump=1` writes parity_x.bin /
           parity_y.bin, and both runs draw the same windows because the sampler depends on nothing
           but seed, B, T and the token count. The gradients those identical inputs produce are then
           diffed with ckpt_equiv's own tolerances, which is what says the whole forward+backward saw
           the same batch and not merely the same ids on the input side.
  [scan]   A compact map makes ids >= V impossible, so the map must let a corpus through that the
           unmapped engine refuses — and the unmapped engine must STILL refuse, or the port has
           quietly become the bug it was written to close.
  [auto]   `vocab_map=auto` finds the map sitting next to the corpus and nothing else. It is the knob
           the Kaggle harness uses, so "looked in exactly one place" has to be the message when the
           file is not there — a silent 65536 under a run recorded as V221 is unrecoverable later.
  [guard]  Resume identity. A different map renumbers different ids into the same rows: the shapes
           match, the curve continues, and the model has been taught a shuffle. Five cases must exit
           2 (a different map's sha1, a checkpoint with no record while a map is in use, a record
           with no map, a map that will not decode, a corpus the map was not built from, an explicit
           V the map contradicts) and one must pass: the same map again. "Record present, no map" is
           the case cfg8 cannot catch — V matches, so nothing in the checkpoint says which ids meant.
  [v221]   The deployed shape at V=221: 90.760.704 params, the number 2.1's RUNS.md cites, and ten
           real steps over the real corpus with no NaN and no trampled tensor. The defect this closes
           measured blocks.0.ffn.value.weight at a grad of 2.196e+03 instead of ~1.1e+01; an
           out-of-range scatter-write does not fail, it wanders into whatever the allocator recycled.

The step-1 loss is REPORTED and not judged: measured here, two runs of ONE path at one seed differ by
~1e-3 absolute at this shape, the same size as the mapped-vs-pre-remapped difference a criterion about
it would have to resolve — the engine's fp32 GEMMs are not bit-reproducible across processes. Any
threshold a same-path pair can straddle is a coin flip. Everything else below is byte-exact (ids),
tolerance-bound (grads) or a refusal (rc=2), and those three carry the verdict.

Run: python3 tests/vocab_map.py          (needs `make train vocab_check`, the corpus and 2.1's map)
     SOW_CORPUS / SOW_VMAP override where they live; KEEP=1 leaves out_vocab/ in place.
     Without the corpus it SKIPS rather than inventing a map, because a synthetic map would only
     test the decoder against itself.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
PROBE = os.path.join(ROOT, "build", "vocab_check")
WORK = os.path.join(ROOT, "out_vocab")
KEEP = bool(os.environ.get("KEEP"))

CORPUS = os.environ.get("SOW_CORPUS") or os.path.normpath(
    os.path.join(ROOT, "..", "..", "2.0", "sow-math", "data_pkg", "math_add8m.bin"))
VMAP = os.environ.get("SOW_VMAP") or os.path.normpath(
    os.path.join(ROOT, "..", "..", "2.1", "sow-math", "data_pkg", "vocab_map.npz"))
DEPLOY_PARAMS = 90760704          # 2.1 RUNS.md, the V221 arm
OLD_VOCAB = 65536

n_checks = 0
fails = []
def ok(name, cond, detail=""):
    global n_checks
    n_checks += 1
    print("  [%s] %s%s" % (name, "ok" if cond else "FAIL", (" — " + detail) if detail else ""))
    if not cond: fails.append(name)
    return cond

def run(extra):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    p = subprocess.run([BIN] + extra, cwd=ROOT, capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr

def probe(path, ids=()):
    p = subprocess.run([PROBE, path] + [str(i) for i in ids], capture_output=True, text=True)
    got, remap = {}, []
    for line in p.stdout.splitlines():
        if "=" not in line: continue
        k, v = line.split("=", 1)
        if k == "remap": remap.append(v)
        else: got[k] = v
    return got, remap

def fnv_le64(arr):
    h = 1469598103934665603
    for byte in np.asarray(arr, dtype="<u8").tobytes():
        h ^= byte
        h = (h * 1099511628211) & (2**64 - 1)
    return "%016x" % h

def npy_bytes(a):
    import io
    b = io.BytesIO(); np.save(b, a); return b.getvalue()

def make_map(path, mode, V, old_max, distinct, tokens, fwd=None, inv=None, stored=False):
    """Write a vocab_map.npz the way 2.1's save_vocab_map does: a zip of .npy entries."""
    import zipfile
    z = zipfile.ZipFile(path, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
    ent = {"mode.npy": npy_bytes(np.array(mode, dtype=str)),
           "vocab_size.npy": npy_bytes(np.array(V, dtype="<i8")),
           "old_max.npy": npy_bytes(np.array(old_max, dtype="<i8")),
           "distinct.npy": npy_bytes(np.array(distinct, dtype="<i8")),
           "corpus_tokens.npy": npy_bytes(np.array(tokens, dtype="<i8")),
           "vocab_sha1.npy": npy_bytes(np.array("deadbeef", dtype=str)),
           "sources.npy": npy_bytes(np.array(["/x/y.bin"], dtype=str))}
    if fwd is not None: ent["fwd.npy"] = npy_bytes(np.asarray(fwd, dtype="<i8"))
    if inv is not None: ent["inv.npy"] = npy_bytes(np.asarray(inv, dtype="<i8"))
    for k, v in ent.items(): z.writestr(k, v)
    z.close()

def compare_to_numpy(name, path, ids):
    """Every element of every table, plus the scalars and the sha1, against what numpy reads."""
    got, remap = probe(path, ids)
    if not ok(name + ":load", got.get("load") == "1", got.get("error", "")[:110]):
        return
    z = np.load(path, allow_pickle=False)
    bad = []
    if got.get("mode") != str(z["mode"].reshape(-1)[0]): bad.append("mode")
    for key in ("vocab_size", "old_max", "distinct", "corpus_tokens"):
        if got.get(key) != str(int(z[key])): bad.append(key)
    if got.get("sha1") != hashlib.sha1(open(path, "rb").read()).hexdigest(): bad.append("sha1")
    if "fwd" in z.files:
        fwd, inv = z["fwd"], z["inv"]
        if got.get("fwd_len") != str(len(fwd)) or got.get("inv_len") != str(len(inv)):
            bad.append("table length")
        else:
            if got.get("fwd_hash") != fnv_le64(fwd): bad.append("fwd elements")
            if got.get("inv_hash") != fnv_le64(inv): bad.append("inv elements")
        want = ["%d:%d" % (r, int(fwd[r])) for r in ids]
    else:
        want = ["%d:%d" % (r, r) for r in ids]         # prefix: ids pass through
    for w in want:
        if w not in remap: bad.append("remap " + w)
    ok(name, not bad, ", ".join(bad) or "%s V=%s fwd_hash=%s" % (
        got.get("mode"), got.get("vocab_size"), got.get("fwd_hash")))

# ------------------------------------------------------------------ prerequisites
for p, what in ((BIN, "build/sow_train (`make train`)"),
                (PROBE, "build/vocab_check (`make vocab_check`)")):
    if not os.path.exists(p): sys.exit("%s missing" % what)
if not os.path.isfile(CORPUS) or not os.path.isfile(VMAP):
    print("vocab_map: SKIP — needs the real corpus (%s) and 2.1's map (%s)." % (CORPUS, VMAP))
    sys.exit(0)
NTOK = os.path.getsize(CORPUS) // 2
SHA1 = hashlib.sha1(open(VMAP, "rb").read()).hexdigest()
if os.path.isdir(WORK): shutil.rmtree(WORK)
os.makedirs(WORK)

SMALL = ["n_layer=2", "micro_bsz=2", "ctx_len=512", "seed=42", "data_warm=1"]

# ---------------------------------------------------------------------- [parse]
print("[parse] the in-tree reader, entry by entry, against numpy")
# The deployed map, on the ids that matter: 0, one the corpus never touches, the largest in use,
# and the last the address space has.
compare_to_numpy("map:deployed", VMAP, (0, 1, 41693, 65535))
rng = np.random.default_rng(7)
perm = rng.permutation(OLD_VOCAB)                      # 512 KB nothing can repeat: every block dynamic
make_map(WORK + "/m_perm.npz", "compact", OLD_VOCAB, OLD_VOCAB - 1, OLD_VOCAB, NTOK, perm,
         np.argsort(perm))
compare_to_numpy("map:incompressible", WORK + "/m_perm.npz", (0, 1, 41693))
make_map(WORK + "/m_stored.npz", "compact", OLD_VOCAB, OLD_VOCAB - 1, OLD_VOCAB, NTOK, perm,
         np.argsort(perm), stored=True)                # ZIP method 0: the no-inflate path
compare_to_numpy("map:stored", WORK + "/m_stored.npz", (0, 65535))
used = np.sort(rng.choice(OLD_VOCAB, 220, replace=False))
fwd_u = np.full(OLD_VOCAB, 220, np.int64); fwd_u[used] = np.arange(220)
inv_u = np.zeros(221, np.int64); inv_u[:220] = used
make_map(WORK + "/m_unk.npz", "compact", 221, int(used.max()), 220, NTOK, fwd_u, inv_u)
compare_to_numpy("map:long-match", WORK + "/m_unk.npz", (0, int(used[-1]), 65535))
make_map(WORK + "/m_prefix.npz", "prefix", 1024, 1023, 1000, NTOK)
compare_to_numpy("map:prefix", WORK + "/m_prefix.npz", (0, 1023))
# One flipped byte in the deflate stream. WHICH check catches it depends on which byte it is (the
# CRC, a short inflate, a broken tree), and any of them is a refusal — what must never happen is a
# map that loads with one wrong element in it.
raw = bytearray(open(VMAP, "rb").read()); raw[len(raw) // 2] ^= 1
open(WORK + "/m_corrupt.npz", "wb").write(bytes(raw))
got, _ = probe(WORK + "/m_corrupt.npz")
ok("map:corrupt", got.get("load") == "0", (got.get("error") or "loaded a corrupt map!")[:100])

# ------------------------------------------------------------------- [remap] exact
print("[remap] the ids the engine feeds the model, against a corpus numpy renumbered itself")
PRE = WORK + "/corpus.compact221.bin"
lut = np.load(VMAP, allow_pickle=False)["fwd"].astype("<u2")
lut[np.fromfile(CORPUS, dtype="<u2")].tofile(PRE)
# 500k tokens of a corpus the map was NOT built from, for the guard that counts tokens.
with open(CORPUS, "rb") as f, open(WORK + "/short.bin", "wb") as t:
    t.write(f.read(1000000))
rc_m, out_m = run(SMALL + ["steps=1", "dump=1", "vocab_map=" + VMAP, "data=" + CORPUS,
                           "out_dir=" + WORK + "/mapped"])
rc_p, out_p = run(SMALL + ["steps=1", "dump=1", "vocab_size=221", "data=" + PRE,
                           "out_dir=" + WORK + "/preremapped"])
ok("remap:runs", rc_m == 0 and rc_p == 0,
   "" if rc_m == rc_p == 0 else (out_m[-200:] + " | " + out_p[-200:]))
def readb(p): return open(p, "rb").read()
xm, xp = readb(WORK + "/mapped/parity_x.bin"), readb(WORK + "/preremapped/parity_x.bin")
ym, yp = readb(WORK + "/mapped/parity_y.bin"), readb(WORK + "/preremapped/parity_y.bin")
at = next((i // 8 for i in range(0, len(xm), 8) if xm[i:i+8] != xp[i:i+8]), None)
ok("remap:x", xm == xp, "%d ids, %s" % (len(xm) // 8,
   "byte-identical" if xm == xp else "first difference at element %d" % at))
ok("remap:y", ym == yp, "%d targets, %s" % (len(ym) // 8,
   "byte-identical" if ym == yp else "differ"))
# Identical inputs, so the gradients out agree to fp32 noise. The tolerances are ckpt_equiv's own.
ATOL, RTOL = 1e-6, 2e-3
def grads(p): return {n: float(v) for n, v in (l.split() for l in open(p))}
gm, gp = grads(WORK + "/mapped/parity_grads.txt"), grads(WORK + "/preremapped/parity_grads.txt")
worst = max(abs(gm[k] - gp[k]) / max(abs(gm[k]), abs(gp[k]), 1e-12) for k in gm)
badg = [k for k in gm if abs(gm[k] - gp[k]) > ATOL + RTOL * max(abs(gm[k]), abs(gp[k]))]
ok("remap:grads", set(gm) == set(gp) and not badg,
   "worst rel diff %.2e over %d params%s" % (worst, len(gm),
                                             "" if not badg else ", first: " + badg[0]))
lm = float(readb(WORK + "/mapped/parity_loss.txt").split()[0])
lp = float(readb(WORK + "/preremapped/parity_loss.txt").split()[0])
# The loss is REPORTED and not judged, and the reason is measured here rather than asserted: two runs
# of ONE path at one seed differ by ~1e-3 absolute at this shape (the second mapped run below; three
# runs of each path spread 2,5e-3 and 1,9e-3), which is the same size as the cross-path difference it
# would have to be a criterion about. Any threshold a same-path pair can straddle is a coin flip, and
# the ids are byte-identical while their gradients agree to 2e-5 — the loss is the weakest of the
# three instruments, so it gets no vote. It is printed because a reader judging this gate should see
# the number, not because the number can tell the two paths apart.
rc_m2, _ = run(SMALL + ["steps=1", "dump=1", "vocab_map=" + VMAP, "data=" + CORPUS,
                        "out_dir=" + WORK + "/mapped2"])
lm2 = float(readb(WORK + "/mapped2/parity_loss.txt").split()[0]) if rc_m2 == 0 else float("nan")
print("      loss (reported, not judged): mapped %.6f and again %.6f — same path %.1e;"
      " pre-remapped %.6f — cross path %.1e" % (
          lm, lm2, abs(lm - lm2), lp, abs(lm - lp)))
ok("remap:second-mapped-run", rc_m2 == 0, "the noise figure above is measured, so the run has to work")

# ---------------------------------------------------------------------- [scan]
print("[scan] the map lets a corpus through that the unmapped engine refuses — and only that")
rc, out = run(SMALL + ["steps=1", "vocab_size=221", "data=" + CORPUS, "out_dir=" + WORK + "/refuse"])
ok("scan:unmapped-refuses", "token ids >= vocab_size=221" in out and "largest seen 41693" in out,
   "the refusal has to name the largest id it saw")
ok("scan:mapped-accepts", ">= vocab_size" not in out_m and "synthetic" not in out_m,
   "the same file under the map must not be refused")

# ---------------------------------------------------------------------- [auto]
print("[auto] vocab_map=auto looks next to the corpus, in exactly one place")
REH = WORK + "/reh"; os.makedirs(REH)
shutil.copy(VMAP, os.path.join(REH, "vocab_map.npz"))
os.symlink(CORPUS, os.path.join(REH, "math_add8m.bin"))
rc, out = run(SMALL + ["steps=1", "vocab_map=auto", "data=" + os.path.join(REH, "math_add8m.bin"),
                       "out_dir=" + WORK + "/auto"])
ok("auto:finds", rc == 0 and "[vocab] map " in out and "65536 -> 221" in out and "V=221" in out,
   out.splitlines()[0][:100] if "[vocab] map " not in out else "found, V=221")
# The MISS has to be produced, not inherited: this used to point `auto` at the real corpus and assume
# nothing sits beside it. True in the repo tree (2.0/sow-math/data_pkg holds only the .bin), false the
# moment the corpus arrives from somewhere that ships its own map next to it -- the HF snapshot of
# tritueviet/sow-math does exactly that, and leg 3c on a Kaggle runner read one FAIL there for a check
# whose premise the runner never had.
BARE = WORK + "/bare"; os.makedirs(BARE)
os.symlink(CORPUS, os.path.join(BARE, "math_add8m.bin"))
rc, out = run(SMALL + ["steps=1", "vocab_map=auto", "data=" + os.path.join(BARE, "math_add8m.bin"),
                       "out_dir=" + WORK + "/auto_none"])
ok("auto:names-the-place", rc == 0 and "no vocab_map.npz next to the corpus" in out and
   "looked for " + BARE + "/vocab_map.npz" in out and "V=65536" in out,
   "a missed map must say where it looked, not just that it looked")

# --------------------------------------------------------------------- [guard]
print("[guard] resume identity: the cases that must exit 2 before the first step")
# A small mapped run WITH a checkpoint, so the resume cases cost seconds instead of a 90 M model.
rc, out = run(SMALL + ["steps=4", "save_every=2", "vocab_map=" + VMAP, "data=" + CORPUS,
                       "out_dir=" + WORK + "/mkckpt"])
MC = WORK + "/mkckpt/ckpt_last.pt"
ok("guard:setup", rc == 0 and os.path.exists(MC) and os.path.exists(MC + ".vmap"),
   "" if rc == 0 else out[-200:])
def resume(extra_args, outname):
    return run(SMALL + ["steps=1", "data=" + CORPUS, "resume=" + MC,
                        "out_dir=" + WORK + "/" + outname] + extra_args)
rc, out = resume(["vocab_map=" + VMAP], "g_same")
ok("guard:same-map-passes", rc == 0 and "matches the checkpoint's record" in out, "sha1 " + SHA1[:12])
# A second map: same V, same corpus, DIFFERENT renumbering. Every shape check passes it.
inv2 = np.zeros(221, np.int64); inv2[:220] = used[::-1]
fwd2 = np.full(OLD_VOCAB, 220, np.int64); fwd2[used[::-1]] = np.arange(220)
make_map(WORK + "/other_map.npz", "compact", 221, int(used.max()), 220, NTOK, fwd2, inv2)
rc, out = resume(["vocab_map=" + WORK + "/other_map.npz"], "g_other")
ok("guard:different-map-fatal", rc == 2 and "Different bytes" in out,
   "the pair cfg8 cannot tell apart must still be refused")
shutil.move(MC + ".vmap", WORK + "/hidden.vmap")
rc, out = resume(["vocab_map=" + VMAP], "g_norec")
shutil.move(WORK + "/hidden.vmap", MC + ".vmap")
ok("guard:no-record-fatal", rc == 2 and "carries no .vmap" in out,
   "an unknown map identity is not a pass")
rc, out = resume(["vocab_size=221"], "g_nomap")
ok("guard:record-without-map", rc == 2 and "was trained through a compact map" in out,
   "V matches, so only the record can catch this one")
rc, out = run(SMALL + ["plan=1", "vocab_map=" + WORK + "/m_corrupt.npz", "data=" + CORPUS])
ok("guard:corrupt-map-fatal", rc == 2 and "m_corrupt.npz" in out,
   "which check catches it depends on which byte flipped; what matters is that the run stops — "
   + (out.splitlines()[-1][:80] if out else ""))
rc, out = run(SMALL + ["plan=1", "vocab_map=" + VMAP, "data=" + WORK + "/short.bin"])
ok("guard:wrong-corpus-fatal", rc == 2 and "was built from" in out and "tokens but" in out,
   "145.479.034 tokens is the fact being checked, not the file name")
rc, out = run(["n_layer=2", "vocab_size=1024", "vocab_map=" + VMAP, "data=" + CORPUS, "plan=1"])
ok("guard:vocab-conflict", rc == 2 and "vocab_size=1024 was passed" in out,
   "an explicit V the map contradicts stops the run instead of being overruled quietly")
rc, out = run(["n_layer=2", "vocab_map=/nope/vocab_map.npz", "data=" + CORPUS, "plan=1"])
ok("guard:missing-path-fatal", rc == 2 and "cannot open" in out, "an explicit path is not optional")
rc, out = run(["n_layer=2", "vocab_map=none", "vocab_size=221", "data=" + CORPUS, "plan=1"])
ok("guard:none-means-none", rc == 0 and "[vocab] map " not in out,
   "vocab_map=none applies no map and leaves V exactly as the caller gave it")

# ---------------------------------------------------------------------- [v221]
print("[v221] the deployed shape: 90.760.704 params and ten real steps over the real corpus")
rc, out = run(["vocab_map=" + VMAP, "data=" + CORPUS, "micro_bsz=2", "ctx_len=512", "steps=10",
               "diag=1", "data_warm=1", "save_every=10", "seed=42", "out_dir=" + WORK + "/v221"])
ok("v221:runs", rc == 0, "" if rc == 0 else out[-300:])
ok("v221:params", ("%d params" % DEPLOY_PARAMS) in out,
   " ".join(l.strip() for l in out.splitlines() if "params" in l)[:110])
nans = [int(m) for m in re.findall(r"nan=(\d+)/", out)]
ok("v221:no-nan", bool(nans) and max(nans) == 0,
   "%d diag lines, worst nan count %s" % (len(nans), max(nans) if nans else "none printed"))
losses = [float(l.split("loss=")[1].split()[0]) for l in out.splitlines() if l.startswith("[step")]
ok("v221:learns", len(losses) >= 5 and all(np.isfinite(losses)) and max(losses) < 12.0 and
   losses[-1] < losses[1], "%.4f -> %.4f over %d steps (ln 221 = %.4f)" % (
       losses[0], losses[-1], len(losses), np.log(221)))
gn = [float(l.split("gnorm=")[1].split()[0]) for l in out.splitlines() if l.startswith("[step")]
# The trample this port closes is one tensor carrying what its peers do not: the rehearsal measured
# blocks.0.ffn.value.weight at 2.196e+03 while the other eleven sat near 1.1e+01. So the check is a
# WITHIN-FAMILY ratio — same parameter name across blocks — not a magnitude and not a share of the
# total: emb.weight legitimately holds 99 % of the step-1 norm here (220 rows, every token in the
# batch touching one of them), and any absolute threshold is a number that has to be re-chosen for
# every shape, lr and step count. A family of blocks disagreeing by 20x is a scatter-write landing
# somewhere it should not, whatever the scale of the run.
tops = re.findall(r"^\s{3}(\S+)\s+([0-9.eE+-]+)$", out, re.M)
fam = {}
for name, v in tops:
    fam.setdefault(re.sub(r"^blocks\.\d+\.", "", name), []).append(float(v))
worst_f, worst_r = "", 0.0
for k, vs in fam.items():
    if len(vs) < 2: continue                      # one member cannot disagree with itself
    med = float(np.median(vs))
    r = max(vs) / max(med, 1e-12)
    if r > worst_r: worst_r, worst_f = r, k
ok("v221:grads-sane", bool(tops) and worst_r < 20.0,
   "worst family %s: max/median %.2f over the top-14 (emb.weight holds %.1f%% of the total gnorm"
   " at step 1, which is what an embedding of a 220-token corpus does)" % (
       worst_f or "none", worst_r, 100.0 * max(float(v) for _, v in tops) / max(gn)))
rec = WORK + "/v221/ckpt_last.pt.vmap"
ok("v221:record-saved", os.path.exists(rec) and SHA1 in open(rec).read(),
   "the record beside the checkpoint is what the resume guard reads")

if not KEEP: shutil.rmtree(WORK, ignore_errors=True)
print("\nvocab_map: %d checks, %d failed — %s" % (
    n_checks, len(fails), "PASS" if not fails else "FAIL: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
