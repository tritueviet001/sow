#!/usr/bin/env python3
"""int8 master + sub-quantum re-encode (PLAN.md §12.2 P3 items 1 and 2a) — storage, not a retrain.

The claim being gated is a narrow one: a ternary matrix may keep 1 B/param instead of 4 B/param
because the ternary projection happens at FORWARD time anyway (`wternary` on the decoded values), so
nothing about the GEMM, the gradient or the optimizer state changes. What can go wrong, one block per
kind of wrong — and only one of them is visible in the loss curve:

  [refuse]    the combinations where the layout cannot be honoured are refused on the host before
              the first cudaMalloc — bitnet=0 (no codes to store: converting would replace a trained
              fp32 weight by its quantisation) and ckpt_fp32 without int8. ZeRO-1 is NOT on this list
              any more: window() carries the SowQW layout and the cut is kept out of every quantised
              matrix, so world>1 is gated by [dp] below instead of by a message.
  [dp]        item 1's second half, on two ranks. Two claims, one of them tolerance-free: the bytes
              (the `[dp] weight phase carries int8 masters` line is a fourth coding of 1 B/param +
              4 B/row, checked against the checkpoint's own shapes and the cut the engine published)
              and the INVARIANT (rank 0's saved file must hold rank 1's matrices exactly as rank 1
              holds them — both sides of that comparison are fl(q*s) of the same bytes, so a gather
              that ships codes but drops the row scales, or fills the wrong rows, is a BIT difference
              rather than an argument about noise). Muon's dpcheck arms cannot make that statement:
              their dumps are fp32 reached by two different summation orders.
  [mem]       src/train.cu:weight_bytes(), scripts/memmodel.py:tern8_bytes() and the engine's own
              [int8] line are three codings of one formula. Charge the whole model 1 B/param instead
              of only the ternary matrices and every int8 rung of §12.1 reads ~1,1 GiB/rank too cheap.
  [roundtrip] a ver-3 checkpoint carries the codes AND one fp32 scale per row. Read from the file, not
              from the engine, so the gate can say the engine wrote the wrong BYTES. Then exactly:
              resume and take a step at lr=0, and the file must come back identical, because
              absmax/127 makes encode a projection. A mean-based scale has no fixed point, so this row
              is the first to fail if someone "simplifies" the quantiser. It also checks the optimizer
              section really is restored — a resume that silently restores no m,v walks away with zero
              momentum, and nothing else in this suite would notice.
  [muon]      Muon writes the master back through its own dead scratch, not through AdamW's path, and it
              is the arm that has to be tested separately: nothing in [dp] exercises a write-back that
              bypasses AdamW, so this block runs at world=1 where the write-back path is the only thing
              left that can lose the update.
              A write-back that lands nowhere keeps every loss curve looking fine for hundreds of
              steps, so the control arm is the same 6 steps at lr=0: the codes must DIFFER, and the
              moved file must still sit on its own absmax grid.
  [shadow]    and the price item 1 levies on TRAINABILITY, paid back by item 2a: with round-to-nearest,
              an update smaller than one code (absmax/127 ~ 1e-3 here, vs ~4e-5/step) is rounded away
              and the next step re-decodes the SAME master, so that matrix never moves. Three arms
              measure it: lr=0 as the initial grid, `int8_sr=0` as the defect and `int8_sr=1` as the
              fix. Acceptance is `moved == all`, plus the fp32 control that says a matrix whose delta
              exceeds its quantum and still sits still is a lost write-back rather than a small grid.
  [stream]    item 2b-i: the dW GEMM runs in row slices the optimizer consumes immediately, so the
              4 B/param accumulator is never born. The loss curve CANNOT gate this — two identical runs
              differ in ~4 % of a matrix's codes because ops.cu's backward ends in atomicAdd — so the
              block judges only exact things: the five [cfg] refusals, `buf` dropping by exactly 6*L per
              step, an lr=0 resume coming back byte-identical through the slice path, and gnorm
              surviving gsq(). The moved-code rate is printed against the same-flag floor rather than
              judged by it; tests/gradcheck.cu [gstream] is the arm that proves the slice arithmetic on
              fixed data (encode/decode row-range byte-exactness, the lda slice-GEMM against the rows of
              the full one, and [gstream-bwd] the real bwd_tern call site: streamed slices against the
              materialised dW on one seeded cotangent). Mutations, measured 07/11, each caught by exactly
              one arm: making the dither slice-local breaks [gstream-rows] sr=1 (798 codes); dropping the
              lda override in bwd_tern survives every API arm and dies in [gstream-bwd] (6140 elements,
              worst 94519x the bound) — which is why the call site has its own arm; and skipping the
              k_gsq fold moves gnorm 8e-4 rel against a 2e-6 floor, which is what [stream]'s gnorm bar
              is sized for. Deleting the grad_clip refusal would silently drop the clip on every slice
              while the curve kept training — that is what the four refusal arms are for.

  [export]    ckpt_fp32=1 writes the decoded matrix into a ver-2 file, which is what keeps sowc2pt.py
              and 2.1's evaluator reading P3 runs; and a ver-3 file into an int8_master=0 run has to
              be refused rather than silently reinterpreted.
  [train]     no NaN, no divergence, less memory than the fp32 run at the same shape. It is NOT where
              the quality price shows: six steps at a warmup lr move the master by so little that the
              curve reads 1e-05 relative, while ~0,7 % of the ternary levels are already different
              from the first forward (tests/gradcheck.cu [tern8] measures that directly, and G3's 500
              questions are where a real cost would appear).

Run against a quantiser mutated to a mean-based scale — the design error absmax/127 replaces, and the
one this layout was chosen to avoid — three checks fail: the row-max code, the lr=0 identity and the
export grid. So the roundtrip rows are load-bearing, not decoration.

Two mutations of item 2a, measured 06/11, because they are different failures:
  `Config::int8_sr = false`, i.e. shipping item 1 alone: exactly the three [shadow] checks fail, and
      NOTHING else does — [roundtrip]/[muon] follow the default, so [shadow] is the only gate that
      knows whether the fix is on.
  the dither's margin dropped (`|d| < 0,5` instead of `<= 0,5*(1 - 2^-12)`): exactly [roundtrip]'s
      lr=0 byte-identity fails, at real model size. gradcheck's [tern8-drift] stays GREEN on the same
      build, because on 16k synthetic elements fl(fl(q*s)/s) == q almost always and never reaches into
      the margin. That is the whole reason the projection is checked here and not only there.
"""
import os
import re
import shutil
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import memmodel  # noqa: E402

GIB = 2 ** 30
L, D, CTX = 4, 384, 256
BIG = ["n_layer=48", "n_embd=4736", "head_size=64", "vocab_size=221", "ctx_len=10240",
       "micro_bsz=1", "accum=1", "world=2", "opt=muon", "grad_ckpt=1"]
# Six steps, and a checkpoint at the end of them: the resume below needs a file with an optimizer
# section, and `sow-final.pt` deliberately has none (it is the artifact that leaves for the evaluator).
CFG = ["n_layer=%d" % L, "n_embd=%d" % D, "head_size=64", "vocab_size=8192", "ctx_len=%d" % CTX,
       "micro_bsz=2", "accum=2", "seed=11", "steps=6", "save_every=6"]
DIRS = ["out_i8_noknob", "out_i8_save", "out_i8_re0", "out_i8_mu0", "out_i8_mu1", "out_i8_muf0",
        "out_i8_muf1", "out_i8_sr0", "out_i8_exp", "out_i8_tr", "out_i8_fp",
        "out_gs_a1", "out_gs_a2", "out_gs_s5", "out_gs_s6", "out_gs_l0_s5", "out_gs_l0_s6",
        "out_i8_dp_w2", "out_i8_dp_w2fp"]

fails, checks = [], 0


def run(out_dir, extra, cfg=CFG, expect_fail=False, inherit_env=False):
    # inherit_env: do NOT pin CUDA_VISIBLE_DEVICES, so a world=2 arm puts rank 0 and rank 1 on two
    # real cards where the box has them (the engine prints which of the two it got). Every other arm
    # is world=1 and keeps the pinned device the file has always used.
    env = dict(os.environ) if inherit_env else \
        dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    cmd = [BIN] + cfg + list(extra)
    if not expect_fail:
        cmd += ["out_dir=" + os.path.join(ROOT, out_dir)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if (p.returncode == 0) == expect_fail:
        sys.exit("sow_train %s %s: rc=%d\n%s\n%s"
                 % (cfg if expect_fail else "", extra, p.returncode,
                    p.stdout[-2000:], p.stderr[-2000:]))
    return p.stdout + p.stderr


def ok(name, cond, detail=""):
    global checks
    checks += 1
    print("  [%-10s] %s%s" % (name, "ok" if cond else "FAIL", (" -- " + detail) if detail else ""))
    if not cond:
        fails.append(name)


# ---- a reader for the FILE. "the engine loads it back fine" is not the claim; the bytes are.
def read_sowc(path):
    leaves, tagged = [], [False]

    def leaf(f):
        nl = struct.unpack("i", f.read(4))[0]
        name = f.read(nl).decode()
        nd = struct.unpack("i", f.read(4))[0]
        shape = [struct.unpack("q", f.read(8))[0] for _ in range(nd)]
        dt = struct.unpack("i", f.read(4))[0] if tagged[0] else 0
        n = 1
        for s in shape:
            n *= s
        if dt == 1:
            codes = f.read(n)
            rows = shape[0] if nd > 1 else 1
            return dict(name=name, shape=shape, dtype=dt, codes=codes,
                        qs=struct.unpack("%df" % rows, f.read(4 * rows)))
        return dict(name=name, shape=shape, dtype=dt, f=struct.unpack("%df" % n, f.read(4 * n)))

    with open(os.path.join(ROOT, path), "rb") as f:
        magic = f.read(4)
        assert magic == b"SOWC", magic
        ver = struct.unpack("i", f.read(4))[0]
        tagged[0] = ver >= 3
        step = struct.unpack("q", f.read(8))[0]
        f.read(8)                                    # tokens_seen
        f.read(32)                                   # the cfg the header refuses a mismatched shape on
        for _ in range(struct.unpack("i", f.read(4))[0]):
            leaves.append(leaf(f))
        if struct.unpack("i", f.read(4))[0]:
            f.read(8)
            for _ in range(struct.unpack("i", f.read(4))[0]):
                leaf(f), leaf(f)                     # m and v, always fp32: quantising state is not on plan
    return dict(ver=ver, step=step, leaves=leaves)


def is_ternary(lx):
    """The engine's own rule (src/model.cu:tern8_takes): 2-D, a `.weight`, not emb/head."""
    return len(lx["shape"]) == 2 and ".weight" in lx["name"] \
        and not lx["name"].startswith(("emb.", "head."))


def signed(c):
    return c - 256 if c >= 128 else c


def run_tern(out_dir, extra, cfg=CFG):
    """A run with the FP32 master (no int8_master=1), returning its ternary-shaped leaves from a ver-2
    file. The delta those leaves show over the same 6 steps is what the int8 grid has to be measured
    against -- without it, "half the matrices did not move" is indistinguishable from "half the
    write-back is lost"."""
    run(out_dir, extra, cfg=cfg)
    return [l for l in read_sowc(out_dir + "/ckpt_last.pt")["leaves"] if is_ternary(l)]


# ---- [refuse] ------------------------------------------------------------------
out = run("", ["int8_master=1", "bitnet=0", "plan=1"], expect_fail=True)
ok("refuse", "needs bitnet=1" in out, "refused on the host: %s"
   % next((l for l in out.splitlines() if "needs bitnet" in l), "no refusal line"))
# int8 + ZeRO-1 stopped being a refusal: window() carries the SowQW layout now (codes + the scale of
# every row the window touches) and every quantised leaf is forced whole by the `whole` list train.cu
# hands attach(). What used to be asserted here -- `[cfg] int8_master=1 + world>1`, on both opt=adamw
# and opt=muon, with the rc=134 that preceded the guard -- is asserted by the [dp] block below, which
# runs the exchange instead of reading its refusal. opt=muon is named because the old message told
# people to switch to it to get around the guard; nothing needs getting around now.
out = run("out_i8_noknob", ["ckpt_fp32=1", "steps=1"])
ok("refuse", "does nothing" in out, "ckpt_fp32=1 with int8_master=0 warns instead of converting")

# ---- [mem] ---------------------------------------------------------------------
t8, p = memmodel.muon_elems(L, D), memmodel.params(L, D, 8192)
scales = 9 * L * D * 4                              # one fp32 row scale per row of the 6 matrices/block
out = run("out_i8_save", ["int8_master=1"])
m = re.search(r"\[int8\] (\d+) ma tran.*?([\d.]+) -> ([\d.]+) GiB/rank \(-([\d.]+)\)", out)
ok("mem", bool(m) and int(m.group(1)) == 6 * L,
   "%d matrices, §12.2 counts 6 per block" % int(m.group(1)) if m else "no [int8] line")
ok("mem", bool(m) and abs(float(m.group(2)) - 4 * t8 / GIB) < 0.01
   and abs(float(m.group(3)) - (t8 + scales) / GIB) < 0.01,
   "line %.2f -> %.2f, formula %.3f -> %.3f GiB for the ternary matrices alone"
   % (float(m.group(2)), float(m.group(3)), 4 * t8 / GIB, (t8 + scales) / GIB) if m else "no [int8] line")
ok("mem", abs(memmodel.tern8_bytes(L, D, 8192) - ((p - t8) * 4 + t8 + scales)) < 1,
   "memmodel %.0f B vs (P-t8)*4 + t8 + 9*L*C = %.0f B"
   % (memmodel.tern8_bytes(L, D, 8192), (p - t8) * 4 + t8 + scales))
# The same arithmetic at the deploy shape, where §12.1's ladder is priced: the planner is host-only,
# so this is a real 13B row and not a scaled-down stand-in.
out = run("", ["int8_master=1", "plan=1"], cfg=BIG).replace(",", "")
m = re.search(r"int8_master=1\s+=> (\d+) ternary params.*?([\d.]+) GiB/rank of master weight instead of ([\d.]+)", out)
want = (3 * memmodel.muon_elems(48, 4736) - 9 * 48 * 4736 * 4) / GIB
ok("mem", bool(m) and int(m.group(1)) == memmodel.muon_elems(48, 4736),
   "13B: planner %s ternary params vs memmodel %d" % (m.group(1) if m else "?", memmodel.muon_elems(48, 4736)))
ok("mem", bool(m) and abs(float(m.group(3)) - float(m.group(2)) - want) < 0.02,
   "13B saving %.2f GiB/rank, formula %.2f" % (float(m.group(3)) - float(m.group(2)), want) if m else "no planner line")

# ---- [roundtrip] ---------------------------------------------------------------
A = read_sowc("out_i8_save/ckpt_last.pt")
tern = [l for l in A["leaves"] if is_ternary(l)]
other = [l for l in A["leaves"] if not is_ternary(l)]
ok("roundtrip", A["ver"] == 3, "ver %d: a model with int8 masters must tag its dtypes" % A["ver"])
ok("roundtrip", len(tern) == 6 * L and all(l["dtype"] == 1 for l in tern)
   and all(l["dtype"] == 0 for l in other),
   "%d/%d ternary leaves at dtype 1, %d others at dtype 0" % (sum(l["dtype"] == 1 for l in tern), len(tern), len(other)))
# The scale is the row absmax/127, so every non-empty row must carry a code of exactly 127 — readable
# from the file alone, and false for any scale that is not the absmax of the row it claims to serve.
# Zero rows are the exception the kernel documents (ffn.value is zero-init): codes 0 at scale 1e-30.
nmax, nzero, bad = 0, 0, 0
for l in tern:
    cols = l["shape"][1]
    for r in range(l["shape"][0]):
        row = l["codes"][r * cols:(r + 1) * cols]
        if max(abs(signed(c)) for c in row) == 0:
            nzero += 1
            continue
        nmax += 1
        bad += max(abs(signed(c)) for c in row) != 127
ok("roundtrip", bad == 0, "%d rows at max code 127, %d empty rows held at scale 1e-30, %d rows not"
   % (nmax, nzero, bad))
ok("roundtrip", all(l["qs"] and all(s > 0 for s in l["qs"]) for l in tern),
   "a row scale of exactly 0 would decode to NaN the first time anything divides by it")

out = run("out_i8_re0", ["int8_master=1", "lr_init=0", "warmup_steps=0", "steps=1", "save_every=1",
                         "resume=out_i8_save/ckpt_last.pt"])
m = re.search(r"\[resume\] optimizer state (\d+)/(\d+)", out)
ok("roundtrip", bool(m) and m.group(1) == m.group(2) and "incomplete" not in out,
   "optimizer state %s/%s restored%s" % (m.group(1) if m else "?", m.group(2) if m else "?",
                                         " -- INCOMPLETE" if "incomplete" in out else ""))
B = read_sowc("out_i8_re0/ckpt_last.pt")
# int8_sr defaults to 1, so this row is also the projection tested AGAINST the dither: an lr=0 step
# re-encodes a decoded master, and any element whose float error plus its dither offset crossed half a
# code would show up as a changed byte here. (tests/gradcheck.cu [tern8-drift] measures the same margin
# on 16k elements for milliseconds; this measures it through the whole save path.)
same = all(a["codes"] == b["codes"] and a["qs"] == b["qs"]
           for a, b in zip(tern, [l for l in B["leaves"] if is_ternary(l)]))
ok("roundtrip", same and A["step"] == 6 and B["step"] == 7,
   "codes+ scales identical after an lr=0 step: %s (step %d -> %d)" % (same, A["step"], B["step"]))

# ---- [muon] --------------------------------------------------------------------
# opt=muon is the ONLY int8 combination the 13B ladder can run today — the ZeRO-1 refusal above forces
# use_muon at world>1, and item 3's Adafactor does not exist yet — and it writes the master back
# through a different door than AdamW (decode into Muon's own dead scratch, k_apply, re-encode:
# src/muon.cu:235-240). The arms above run the AdamW branch, so this is not redundant.
# Two arms, same seed, 6 steps: one at lr=0 as the control. The witness that the update REACHES the
# codes is the zero-init set (att.output, ffn.value): their row scale is the kernel's 1e-30 floor, so
# their quantum is ~0 and ANY real update must move their codes. Write-back into a scratch instead of
# into `q` and they would sit at code 0 forever while every loss curve looked fine for hundreds of
# steps -- which is exactly the failure this pair was added to catch.
def zero_rows(l):
    cols = l["shape"][1]
    return sum(1 for r in range(l["shape"][0])
               if set(l["codes"][r * cols:(r + 1) * cols]) == {0})


def grid_off(leaves):
    """Rows whose max code is not 127, ignoring the all-zero rows the encoder deliberately parks at
    scale 1e-30 (an empty row has no absmax to serve, so it has no grid)."""
    return sum(1 for l in leaves for r in range(l["shape"][0])
               if (row := l["codes"][r * l["shape"][1]:(r + 1) * l["shape"][1]]) != b""
               and set(row) != {0} and max(abs(signed(c)) for c in row) != 127)


u0 = run("out_i8_mu0", ["int8_master=1", "opt=muon", "lr_init=0", "warmup_steps=0"])
u1 = run("out_i8_mu1", ["int8_master=1", "opt=muon"])
ok("muon", "[opt] Muon" in u1 and "[opt] Muon" in u0, "the arms really ran Muon")
T0 = [l for l in read_sowc("out_i8_mu0/ckpt_last.pt")["leaves"] if is_ternary(l)]
T1 = [l for l in read_sowc("out_i8_mu1/ckpt_last.pt")["leaves"] if is_ternary(l)]
ok("muon", len(T0) == len(T1) == 6 * L, "%d vs %d ternary matrices" % (len(T0), len(T1)))
at0 = [i for i, l in enumerate(T0) if zero_rows(l) > 0]
moved = sum(1 for a, b in zip(T0, T1) if a["codes"] != b["codes"])
ok("muon", at0 and all(T0[i]["codes"] != T1[i]["codes"] for i in at0),
   "%d zero-init matrices (rows at scale 1e-30) all moved: the update reaches `q`, not a scratch"
   % len(at0))
ok("muon", grid_off(T0) == 0 and grid_off(T1) == 0,
   "rows off their own absmax grid: %d at lr=0, %d after Muon -- re-encode is still the projection"
   % (grid_off(T0), grid_off(T1)))
# ---- [dp] ------------------------------------------------------------------------
# Task #25: what the weight exchange carries when a leaf has no fp32 payload. The shape is the one
# muon_dp uses (12 ternary matrices over 2 blocks, 742.656 params), so the cut has to move off a matrix
# and the peer range is a real mix of quantised and fp32 leaves. Two claims:
#   (bytes)    the engine's `[dp] weight phase carries int8 masters` line is a fourth coding of
#              1 B/param + 4 B/row next to train.cu:weight_bytes(), memmodel.tern8_bytes() and the
#              [int8] line — judged here as "it fires on an int8 run and NOT on the fp32 run at the
#              same shape", because its numbers are rounded MB at a 0,37 MB range and would only look
#              exact by accident. Per direction, since the shape that motivated the change was the
#              deployed one, where the midpoint cut leaves every quantised matrix on one side and
#              emb+head on the other: an inbound-only reading printed nothing there while the outbound
#              half was carrying a third of its fp32 size.
#   (identity) rank 0's checkpoint must hold rank 1's matrices exactly as rank 1 holds them. Both sides
#              of that comparison are fl(q*s) of the same bytes — one reconstructed in Python from the
#              ver-3 file, one written by each rank's own dpcheck dump — so a gather that ships codes
#              and drops the row scales, or fills the wrong rows, is a BIT difference. Muon's dpcheck
#              arms cannot say that: their dumps are fp32 reached by two different summation orders,
#              and this one is the exchange, not the arithmetic.
DPB = ["n_layer=2", "n_embd=128", "head_size=64", "vocab_size=1024", "ctx_len=64", "chunk_len=16",
       "micro_bsz=1", "accum=1", "seed=7", "grad_ckpt=1", "ce_chunk=512", "warmup_steps=0",
       "int8_master=1", "dpcheck=1"]
S2 = ["steps=2", "save_every=2"]
w2 = run("out_i8_dp_w2", ["world=2"] + S2, cfg=DPB, inherit_env=True)
w2fp = run("out_i8_dp_w2fp", ["int8_master=0", "world=2"] + S2, cfg=DPB, inherit_env=True)
m = re.search(r"own \[(\d+),(\d+)\) peer \[(\d+),(\d+)\)", w2)
ok("dp", bool(m), "the run published its flat cut, so the two checks below are about the range the "
                  "exchange actually used" + ("" if m else " -- no [ddp] line"))
cut = int(m.group(2))
A2 = read_sowc("out_i8_dp_w2/ckpt_last.pt")["leaves"]
nq = lambda l: int(np.prod(l["shape"]))
offs, acc = [], 0
for l in A2:
    offs.append((acc, nq(l)))
    acc += nq(l)
total = acc
straddle = [l["name"] for (o, n), l in zip(offs, A2) if is_ternary(l) and o < cut < o + n]
ok("dp", not straddle, "no quantised matrix crosses the cut (%d of %d are int8): a row scale never has "
                       "two owners%s" % (sum(is_ternary(l) for l in A2), len(A2),
                                         "" if not straddle else " -- " + ", ".join(straddle)))
pk = re.search(r"weight phase carries int8 masters: this rank ships ([\d.]+) MB instead of ([\d.]+),"
               r" receives ([\d.]+) instead of ([\d.]+)", w2)
if pk:
    send, send32, recv, recv32 = (float(g) for g in pk.groups())
    # Either direction packing counts: which side of the flat vector holds the quantised matrices is a
    # property of the cut, not of int8 master. `<=` on the other direction keeps that honest instead of
    # failing a gate over shard composition.
    ok("dp", (send < send32 or recv < recv32) and send <= send32 and recv <= recv32,
       "the gather reports itself packed in both directions: %.1f of %.1f MB shipped, %.1f of %.1f"
       " received" % (send, send32, recv, recv32))
else:
    ok("dp", False, "no packed-bytes line on an int8 world=2 run")
ok("dp", "weight phase carries int8 masters" not in w2fp,
   "and the fp32 run at the same shape prints no such line -- the number is a measurement, not a caption")
# The identity itself. rank 0's file in checkpoint order == rank 0's dump (its own range) followed by
# rank 1's dump (the range rank 0 received and must now hold).
def decoded(l):
    if l["dtype"] == 1:
        q = np.frombuffer(l["codes"], dtype=np.int8).astype(np.float32)
        s = np.array(l["qs"], dtype=np.float32)
        return (q.reshape(-1, l["shape"][1]) * s[:, None]).reshape(-1)
    return np.array(l["f"], dtype=np.float32)


full = np.concatenate([decoded(l) for l in A2])
dump = np.concatenate([np.fromfile("out_i8_dp_w2/dp_w_r%d.bin" % r, dtype=np.float32) for r in (0, 1)])
peer = sum(1 for (o, n), l in zip(offs, A2) if o >= cut and is_ternary(l))
ok("dp", full.size == dump.size == total and bool((full == dump).all()),
   "%d of %d elements identical BIT for BIT between rank 0's checkpoint and the two ranks' dumps -- the "
   "%d matrices it never stepped arrived as codes+row scales" % (total, dump.size, peer))
# The failure this row exists for: if only the codes crossed and the scales stayed home, the two would
# still agree on every fp32 leaf and on rank 0's own matrices, and disagree on exactly the quantised
# peer-owned ones. Say which subset broke, instead of one number that cannot say.
if full.size == dump.size and not bool((full == dump).all()):
    bad = [l["name"] for (o, n), l in zip(offs, A2) if o >= cut and not (
        full[o:o + n] == dump[o:o + n]).all()]
    ok("dp", False, "mismatched peer leaves: %s" % ", ".join(bad[:6]))
print("  [dp         ] world=2 on %s: cut at %d of %d params, %d int8 matrices in the peer range, "
      "%s MB packed vs %s MB fp32 per rank per phase"
      % ("two cards" if "rank 0 -> device 0, rank 1 -> device 1" in w2 else "one shared card",
         cut, total, peer, pk.group(1) if pk else "?", pk.group(2) if pk else "?"))

# ---- [shadow] ------------------------------------------------------------------
# THE number item 1 levies on TRAINABILITY, and the number item 2a pays back. With round-to-nearest,
# k_apply adds the update to a DECODED copy and tern8_encode rounds it back, so a step below half a
# code is discarded -- and the next step re-decodes the SAME master and discards again. A matrix under
# its quantum (absmax/127 ~ 1e-3 here, against ~4e-5/step) does not train slowly, it does not train.
# Three arms, one seed, the same six steps: T0 = lr=0 (the initial grid every arm is compared against),
# T1 = the DEFAULT (which is int8_sr=1, so this row also proves the fix is what ships), and S0 =
# int8_sr=0 (item 1 alone: the defect, kept measured so the fix has a number to be better than).
# Acceptance is `moved == all` for the default arm. It is guarded from both sides: the int8_sr=0 arm
# must freeze at least one of them (that is the knob being wired), and it must never freeze one whose
# fp32 delta exceeded its own quantum -- that would be a lost write-back wearing the grid's clothes.
u_sr0 = run("out_i8_sr0", ["int8_master=1", "opt=muon", "int8_sr=0"])
S0 = [l for l in read_sowc("out_i8_sr0/ckpt_last.pt")["leaves"] if is_ternary(l)]
F0 = run_tern("out_i8_muf0", ["opt=muon", "lr_init=0", "warmup_steps=0"])
F1 = run_tern("out_i8_muf1", ["opt=muon"])
upd = [max(abs(x - y) for x, y in zip(a["f"], b["f"])) for a, b in zip(F0, F1)]
qtm = [sum(l["qs"]) / len(l["qs"]) for l in T0]          # mean row quantum of the int8 master
mv0 = [a["codes"] != b["codes"] for a, b in zip(T0, S0)]
mv1 = [a["codes"] != b["codes"] for a, b in zip(T0, T1)]
ratio = [u / q for u, q in zip(upd, qtm)]
# A row still sitting at the encoder's 1e-30 floor has no grid to be under, so its ratio is ~1e30 and
# says nothing; those are the zero-init matrices and they are reported by count instead.
sane = [i for i in range(len(T0)) if qtm[i] > 1e-20]
rng = lambda v: "%.2f..%.2f" % (min(v), max(v)) if v else "n/a"
frz = [ratio[i] for i in sane if not mv0[i]]             # the defect, as a number
mob = [ratio[i] for i in sane if mv0[i]]
print("  [shadow    ] %d/%d matrices move at int8_sr=0, %d/%d at the default. Of the %d with a real "
      "grid: %d frozen at update/quantum %s against %d moved at %s (6-step delta ~%.2e, quantum ~%.2e); "
      "%d zero-init move by construction"
      % (sum(mv0), len(S0), sum(mv1), len(T1), len(sane), len(frz), rng(frz), len(mob), rng(mob),
         max(upd), max(qtm[i] for i in sane), len(T1) - len(sane)))
ok("shadow", all(mv1), "acceptance `moved == all`: %d/%d move with the default re-encode, against "
   "%d/%d at int8_sr=0 over the same 6 steps" % (sum(mv1), len(T1), sum(mv0), len(S0)))
ok("shadow", bool(frz) and sum(mv0) < sum(mv1),
   "the knob is what freezes them, not the run: the two arms disagree on %d matrices"
   % sum(1 for a, b in zip(mv0, mv1) if a != b))
ok("shadow", "dither" in u1 and "round-to-nearest" in u_sr0,
   "both arms print which re-encode they ran, so a passed `moved` cannot be attributed to the wrong "
   "knob")
# A matrix that froze while its fp32 delta was ALREADY above the quantum is not a grid problem -- it is
# a write-back that lands nowhere, which is the failure mode this arm exists to rule out.
unexplained = [(T0[i]["name"], upd[i], qtm[i]) for i in sane if upd[i] >= qtm[i] and not mv0[i]]
ok("shadow", not unexplained,
   "%d matrices froze at int8_sr=0 with delta >= quantum; all %d frozen ones sit under it"
   % (len(unexplained), len(frz)))

# ---- [stream] ------------------------------------------------------------------
# PLAN 12.2 P3 item 2b-i: dW is computed `gs_rows` rows at a time and handed to the optimizer inside
# the backward, so the 4 B/param accumulator is never born. What the loss curve cannot tell (the
# butterfly in ops.cu's atomicAdd moves ~4 % of a matrix's CODES between two IDENTICAL runs, measured
# below as `repro`), this block does not try to judge: it judges the EXACT things — the arena's buffer
# count, the refusals, and what an lr=0 step must not change — and prints the curve.
# Arms: A1 = base, A2 = a second identical base run (the floor), S5 = gs_rows=512 >= Cout -> ONE slice,
# bit-identical arithmetic by construction, S6 = gs_rows=64 -> six slices, where cublas may re-associate.
# Seven refusals/arms, each a different way item 2b-i could be wrong:
#   the five [cfg] refusals (train.cu's grad_stream block) — each reachable condition of §12.2 item 2b,
#       checked with rc=2 and the word that names WHY, because a knob that quietly redefines a step
#       still prints a plausible curve;
#   buf drops EXACTLY 6*L per step, the accumulator count the item exists to remove;
#   an lr=0 resume through the stream must return the checkpoint byte-for-byte (encode is a projection,
#       so this is exact even with atomics in the graph — the strongest arm here);
#   gnorm must sit at the floor (gsq() folds the slice squares; M1 shows a dropped fold is 8e-4 rel);
#   the moved-code rate, stream-vs-base, printed against the repro floor — a statistic, not a verdict.
A1 = ["accum=1" if x == "accum=2" else x for x in CFG]     # the stream's own pre-conditions
GS = ["int8_master=1", "grad_clip=0"]
out = run("", ["grad_stream=1", "plan=1"], cfg=A1, expect_fail=True)
ok("stream", "needs int8_master=1" in out, "refused: an fp32 leaf has no 4 B/param accumulator to skip")
out = run("", ["grad_stream=1", "int8_master=1", "opt=muon", "plan=1"], cfg=A1, expect_fail=True)
ok("stream", "Newton-Schulz" in out, "refused: Muon needs the WHOLE matrix, so the slices would be"
                                     " rebuilt into exactly the buffer item 2b removes")
out = run("", ["grad_stream=1", "int8_master=1", "accum=2", "grad_clip=0", "plan=1"], cfg=A1,
          expect_fail=True)
ok("stream", "2b-ii" in out, "refused at accum>1: interleaved fwd/bwd would turn one accumulated step"
                              " into %d inner-loop steps — a different algorithm, not a rounding error" % 2)
out = run("", ["grad_stream=1", "int8_master=1", "grad_clip=1", "plan=1"], cfg=A1, expect_fail=True)
ok("stream", "gscale" in out, "refused with a global clip: gscale exists only AFTER the backward, the"
                              " first slice is applied BEFORE it")
# The fifth refusal is the one [dp] above made reachable: while int8+world>1 was refused two blocks
# earlier, grad_stream+world>1 could not be reached at all and the guard was deliberately not written.
# Now the exchange carries SowQW, so the only thing left standing between the stream and two ranks is
# the mailbox itself -- the ZeRO exchange reads and writes W->grad, and a streamed leaf has none.
out = run("", ["grad_stream=1", "int8_master=1", "accum=1", "grad_clip=0", "world=2", "plan=1"],
          cfg=A1, expect_fail=True)
ok("stream", "mailbox" in out and "2b-ii" in out,
   "refused at world>1 for its own reason now: the buffer item 2b removes is where the peer's averaged"
   " gradient lands")

a1 = run("out_gs_a1", GS, cfg=A1)
a2 = run("out_gs_a2", GS, cfg=A1)
s5 = run("out_gs_s5", GS + ["grad_stream=1", "gs_rows=512"], cfg=A1)
s6 = run("out_gs_s6", GS + ["grad_stream=1", "gs_rows=64"], cfg=A1)


def lastline(o):
    return [l for l in o.splitlines() if l.startswith("[step")][-1]


def num(o, pat):
    return float(re.search(pat, lastline(o)).group(1))


buf = lambda o: int(re.search(r"buf (\d+) hit", lastline(o)).group(1))
ok("stream", "lát 64 hàng" in s6 and "lát 512 hàng" in s5,
   "the engine says which knob ran and at what slice size (the [grad_stream] line)")
ok("stream", all(buf(o) == buf(a1) - 6 * L for o in (s5, s6)),
   "buf %d -> %d per step at L=%d: the drop is exactly 6*L = %d, the accumulator buffers item 2b removes"
   % (buf(a1), buf(s6), L, 6 * L))
ok("stream", buf(s5) == buf(s6), "gs_rows=512 >= Cout costs the SAME buffers as gs_rows=64 (%d): the"
                                  " memory win does not depend on the slice size" % buf(s6))
gn1, gn6 = num(a1, r"gnorm=([\d.]+)"), num(s6, r"gnorm=([\d.]+)")
ok("stream", gn6 > 0 and abs(gn6 - gn1) < 2e-4 * gn1,
   "gnorm %.3f -> %.3f through the stream, %.1e rel — at the butterfly floor (two identical runs are"
   " 2e-6 apart), and 4x clear of the M1 mutant (dropping the k_gsq fold moves it 8e-4 rel at this"
   " shape: the streamed matrices are a slice of the norm, not all of it, so the bar is a ratio to the"
   " floor, not an eyeball)" % (gn1, gn6, abs(gn6 - gn1) / gn1))
# The exact arm: lr=0 makes the update zero, encode is a projection, so a resume through the stream may
# NOT change a single byte — atomics and slice order included. This is the only byte-exact parity claim
# the item can make, and it is made against the [roundtrip] arm's non-stream equivalent.
for nm, ex in [("s5", ["gs_rows=512"]), ("s6", ["gs_rows=64"])]:
    out = run("out_gs_l0_" + nm, GS + ["grad_stream=1"] + ex +
              ["lr_init=0", "warmup_steps=0", "steps=1", "save_every=1", "resume=out_gs_a1/ckpt_last.pt"],
              cfg=A1)
    C, Dd = read_sowc("out_gs_a1/ckpt_last.pt"), read_sowc("out_gs_l0_%s/ckpt_last.pt" % nm)
    same = all(a["codes"] == b["codes"] and a["qs"] == b["qs"]
               for a, b in zip([l for l in C["leaves"] if is_ternary(l)],
                               [l for l in Dd["leaves"] if is_ternary(l)]))
    ok("stream", same, "gs_rows=%s at lr=0: %d rows of codes+scales come back byte-identical through"
                       " the slice path" % (ex[0].split("=")[1], 6 * L))
# The rate, printed against the floor. NO ceiling is claimed from slicing arithmetic alone here:
# tests/gradcheck.cu [gstream] is the arm that judges it on fixed data.
TA = {l["name"]: l for l in read_sowc("out_gs_a1/ckpt_last.pt")["leaves"] if is_ternary(l)}


def coderate(X):
    n = sum(len(l["codes"]) for l in TA.values())
    d = sum(sum(1 for a, b in zip(l["codes"], TA[k]["codes"]) if a != b) for k, l in X.items())
    return d, n


RA = {l["name"]: l for l in read_sowc("out_gs_a2/ckpt_last.pt")["leaves"] if is_ternary(l)}
R5 = {l["name"]: l for l in read_sowc("out_gs_s5/ckpt_last.pt")["leaves"] if is_ternary(l)}
R6 = {l["name"]: l for l in read_sowc("out_gs_s6/ckpt_last.pt")["leaves"] if is_ternary(l)}
d0, nc = coderate(RA)
d5, _ = coderate(R5)
d6, _ = coderate(R6)
print("  [stream      ] %d steps, %d codes: repro-vs-repro %.2e (%d), gs512 %.2e (%d), gs64 %.2e (%d)"
      " | vram %.2f -> %.2f GB, kt/s %.1f -> %.1f -- loss curves printed, not judged (the floor is the"
      " butterfly)" % (6, nc, d0 / nc, d0, d5 / nc, d5, d6 / nc, d6,
                       num(a1, r"vram ([\d.]+) GB"), num(s6, r"vram ([\d.]+) GB"),
                       num(a1, r"([\d.]+) kt/s"), num(s6, r"([\d.]+) kt/s")))
# A broken slice arithmetic (wrong pitch, wrong row0) lands orders above the floor; the floor itself is
# the atomic butterfly, identical for every arm. The max(0.10, ...) guard keeps a quiet GPU (floor ~0)
# from turning a proportional bound into an exactness demand the butterfly cannot meet.
ok("stream", d5 <= max(3 * d0, 0.10 * nc) and d6 <= max(3 * d0, 0.10 * nc),
   "stream-vs-base code rate %.2e / %.2e against the same-flag floor %.2e: slicing adds no arithmetic"
   " noise beyond the butterfly (gradcheck [gstream] judges the slicing itself on fixed data)"
   % (d5 / nc, d6 / nc, d0 / nc))

# ---- [export] ------------------------------------------------------------------
out = run("out_i8_exp", ["int8_master=1", "ckpt_fp32=1"])
E = read_sowc("out_i8_exp/ckpt_last.pt")
ok("export", E["ver"] == 2 and all(l["dtype"] == 0 for l in E["leaves"]),
   "ver %d, %d leaves -- the evaluator reads a plain fp32 weights file" % (E["ver"], len(E["leaves"])))
# The exported fp32 must be a FIXED POINT of the int8 path: requantising what the file holds gives the
# same numbers back. If it does not, the export is a lossy step that every later resume compounds.
bad = 0
for l in E["leaves"]:
    if not is_ternary(l):
        continue
    cols = l["shape"][1]
    for r in range(l["shape"][0]):
        row = l["f"][r * cols:(r + 1) * cols]
        s = max(max(abs(v) for v in row), 1e-30) / 127.0
        # Tolerance well inside one grid step (s), so this still catches a value that is merely close.
        bad += any(abs(round(v / s) * s - v) > 1e-4 * s for v in row)
ok("export", bad == 0, "%d rows off their own int8 grid -- the export is requantising" % bad)
out = run("", ["int8_master=0", "steps=1", "resume=out_i8_save/ckpt_last.pt"], expect_fail=True)
ok("export", "stores an int8 master" in out, "a ver-3 file read by an fp32 run must refuse, not decode")

# ---- [train] -------------------------------------------------------------------
pick = lambda line, key: float(re.search(key + r"=([0-9.eE+-]+)", line).group(1))
steps = lambda o: [l for l in o.splitlines() if l.startswith("[step")]
s8 = steps(run("out_i8_tr", ["int8_master=1"]))
sf = steps(run("out_i8_fp", []))
worst_l = max(abs(pick(a, "loss") - pick(b, "loss")) / pick(b, "loss") for a, b in zip(s8, sf))
worst_g = max(abs(pick(a, "gnorm") - pick(b, "gnorm")) / pick(b, "gnorm") for a, b in zip(s8, sf))
pk8 = float(re.search(r"\(peak ([\d.]+)", s8[-1]).group(1))
pkf = float(re.search(r"\(peak ([\d.]+)", sf[-1]).group(1))
print("  [train      ] %d steps: worst rel loss %.3e gnorm %.3e | peak %.2f vs %.2f GiB"
      % (len(s8), worst_l, worst_g, pk8, pkf))
# The bound is a "the two paths are the same computation" check, not a measurement of item 1's price:
# ~0,7 % of the ternary levels differ from the first forward (tests/gradcheck.cu [tern8]), but six
# steps inside a warmup move the master so little that the curves still agree to 1e-05. A broken
# decode, an in-place `wternary` that corrupts Weff, or an optimizer that forgets to re-encode all
# blow far past 2 % -- that is what this catches. The price itself is G3's question.
ok("train", worst_l < 0.02 and worst_g < 0.05, "loss %.3e gnorm %.3e" % (worst_l, worst_g))
ok("train", all(pick(l, "loss") == pick(l, "loss") and pick(l, "gnorm") < 1e9 for l in s8), "NaN/inf")
ok("train", pk8 <= pkf, "int8 peak %.2f must not exceed fp32 %.2f at the same shape" % (pk8, pkf))

for d in DIRS:
    shutil.rmtree(os.path.join(ROOT, d), ignore_errors=True)

print("\nint8_master: %d checks, %d failed -- %s"
      % (checks, len(fails), "PASS" if not fails else "FAIL " + str(fails)))
sys.exit(1 if fails else 0)
