#!/usr/bin/env python3
"""lr_schedule — the LR schedule is keyed to GLOBAL tokens, at both ends.

`lr_at()` takes (tokens_seen, tokens_per_step) and 2.1 defines that step as ctx*micro*world*accum
(sow_math_train_fp32.py:6115). 2.2 passed the MICRO-BATCH count while `tokens_seen` grew by the
global one, so the warmup burned accum*world times too fast: the deployed `warmup_steps=267` was
over in 44 steps on world=2 accum=3 (89 on the one-card epoch run), and the model got full lr before
its statistics had anything to say. The Muon+DP quality run then stopped at lr 1,42e-04 = 2,36x
lr_final because the `exit_tokens` it was handed (144.953.856) was a horizon it never reached
(runs/kaggle-muon-qual-t4.log) -- and the two questions it missed are exactly the two 2.1 lost
mid-training and regained when its cosine completed (103/118 -> 117/118 -> 118/118 on
'-861 + 421' = '-450' and '-73 + 920' = '857').

Both failures are invisible in a loss curve, so they are pinned here by the lr COLUMN:

  * [global] warmup ends after `warmup_steps` GLOBAL steps, not after warmup/accum.
  * [noexit] exit_tokens=0 stays honest about annealing nothing (and says so).
  * [full]   an endpoint equal to the run's own travel anneals to lr_final.
  * [cut]    an endpoint the run cannot reach SHOUTS, with the number it should have used.
             It is warned about, never rewritten: a session of a multi-session plan is exactly the
             case where the horizon is supposed to be longer than this process.
  * [prefix]  a run that ends inside its warmup is a PREFIX of someone else's plan: labelled, no
              shouting -- the 40-step comparison legs live here and their lr column is not lr_init.
  * [split]  and the proof that rewriting would have been wrong -- 6 steps + a resume of 6 lands on
             the same lr column as one fresh run of 12. That is what the token keying buys, and a
             per-process clamp would have quietly broken it.

Run: python3 tests/lr_schedule.py
"""
import csv
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")

# accum=3 with micro=1 x ctx=64: global step = 192 tokens, micro-batch = 64. A factor of 3 is enough
# to tell the two conventions apart, and world=1 keeps the gate to one process.
BASE = ["n_layer=2", "n_embd=128", "head_size=64", "vocab_size=1024", "ctx_len=64", "chunk_len=16",
        "micro_bsz=1", "accum=3", "seed=7", "grad_ckpt=1", "ce_chunk=512"]
TOK_STEP = 64 * 3
LR_INIT, LR_FINAL = 6e-4, 6e-5
fails = 0


def gate(ok, why):
    global fails
    if not ok:
        fails += 1
        print("FAIL: " + why)
    return ok


def run(tag, extra, wipe=True):
    out = os.path.join(ROOT, "out_lr_" + tag)
    if wipe and os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    p = subprocess.run([BIN] + BASE + ["out_dir=" + out, "log_every=1"] + extra,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("sow_train %s failed (rc=%d):\n%s\n%s" % (tag, p.returncode, p.stdout[-2000:],
                                                            p.stderr[-2000:]))
    rows = list(csv.DictReader(open(os.path.join(out, "train_log.csv"))))
    lrs = {int(r["step"]): float(r["lr"]) for r in rows}
    toks = {int(r["step"]): int(r["tokens"]) for r in rows}
    lr_line = [ln for ln in p.stdout.splitlines() if ln.startswith("[lr]")]
    return {"lr": lrs, "toks": toks, "lrline": "\n".join(lr_line), "out": out}


def near(a, b, tol=0.02):
    return abs(a - b) <= tol * abs(b)


# ---------------------------------------------------------------- [global]
# warmup_steps=6 => the ramp covers 6 x 192 = 1152 tokens. Step 3 starts at 384 = 1/3 through it;
# under the micro-batch convention 384 would already be the END of the ramp (6 x 64 = 384).
a = run("global", ["warmup_steps=6", "steps=12", "exit_tokens=0"])
gate(near(a["lr"][3], LR_INIT * (0.01 + 0.99 * 384.0 / (6 * TOK_STEP)), 0.05),
     "[global] step 3 lr=%g, expected %.3e (1/3 through a 6-GLOBAL-step ramp). At %.3e the warmup "
     "ended after 6 MICRO-batch steps -- the accum*world factor is back."
     % (a["lr"][3], LR_INIT * (0.01 + 0.99 * 384.0 / (6 * TOK_STEP)), LR_INIT))
gate(near(a["lr"][7], LR_INIT, 0.001),
     "[global] step 7 lr=%g != lr_init=%g: the ramp did not end at step 6" % (a["lr"][7], LR_INIT))
gate(near(a["lr"][12], LR_INIT, 0.001),
     "[global] step 12 lr=%g: past the ramp lr must hold (exit_tokens=0)" % a["lr"][12])
print("[global] ramp ends after %d global steps (step 3 lr=%.3e, step 7 lr=%.3e)"
      % (6, a["lr"][3], a["lr"][7]))

# ---------------------------------------------------------------- [noexit]
gate(a["lrline"].startswith("[lr] exit_tokens=0"),
     "[noexit] the run that anneals nothing must say so. First [lr] line: %r" % a["lrline"][:90])

# ---------------------------------------------------------------- [full]
own = 12 * TOK_STEP
b = run("full", ["warmup_steps=2", "steps=12", "exit_tokens=%d" % own])
gate("[lr] cosine completes" in b["lrline"],
     "[full] exit_tokens == this run's travel should read as a completed cosine, got: %r"
     % b["lrline"][:140])
m = re.search(r"\-> ([0-9.eE+-]+) at the last step", b["lrline"])
gate(m is not None and near(float(m.group(1)), LR_FINAL, 0.02),
     "[full] the announced last-step lr is %s, not lr_final=%.1e"
     % (m.group(1) if m else "<no match>", LR_FINAL))
gate(b["lr"][12] < LR_INIT * 0.2,
     "[full] step 12 lr=%g should be well below lr_init by the end of a 12-step cosine" % b["lr"][12])

# ---------------------------------------------------------------- [cut]
# own = 2304 tokens against a 4608 horizon, past the 384-token warmup: the cosine is cut at 45 % of
# its travel, which is the incident in miniature.
c = run("cut", ["warmup_steps=2", "steps=12", "exit_tokens=%d" % (2 * own)])
gate("[lr] !! this process ends at" in c["lrline"],
     "[cut] a horizon the run cannot reach is the defect that cost the quality run its anneal -- it "
     "must SHOUT. Got: %r" % c["lrline"][:140])
travel = re.search(r"ends at (\d+)% of its cosine", c["lrline"])
gate(travel is not None and 35 <= int(travel.group(1)) <= 60,
     "[cut] the line must name the travel it cut (expected ~45%%, got %r)"
     % (travel.group(1) if travel else "<no match>"))
gate("pass exit_tokens=%d;" % own in c["lrline"],
     "[cut] the warning has to name the number the run should have used (%d). Got: %r"
     % (own, c["lrline"][:220]))
gate(c["lr"][12] > 3 * LR_FINAL,
     "[cut] step 12 lr=%g: cutting the cosine at 45%% leaves the model hot, and a score read off it "
     "is a score of a half-annealed run" % c["lr"][12])

# ---------------------------------------------------------------- [prefix]
# The 40-step comparison legs: they never leave the ramp, so there is no cosine to cut and no shouting
# to do -- but the lr they print is NOT lr_init either, and that has to be said out loud.
p = run("prefix", ["warmup_steps=267", "steps=12", "exit_tokens=144953856"])
gate("[lr] prefix:" in p["lrline"] and "!!" not in p["lrline"],
     "[prefix] a run that ends inside its warmup must be labelled as a prefix, not as a cut cosine "
     "(and not as a completed one). Got: %r" % p["lrline"][:140])
gate(p["lr"][12] < LR_INIT * 0.1,
     "[prefix] step 12 lr=%g should still be climbing the ramp" % p["lr"][12])
print("[prefix] 12 steps of a 267-step warmup reads as: %s" % p["lrline"][:120])

# ---------------------------------------------------------------- [rampbound]
# exit_tokens BEFORE the end of the warmup: prog is clamped at 0 forever, so the cosine never starts.
# This is the shape of the dp1 recipe in README (exit_tokens=819200 against a 267-step warmup). It has
# to be named, not printed as if it annealed -- and it must behave exactly like the bare ramp.
r = run("rampbound", ["warmup_steps=267", "steps=12", "exit_tokens=1000"])
gate("[lr] !! exit_tokens" in r["lrline"] and "anneals nothing" in r["lrline"],
     "[rampbound] a horizon inside the warmup is a misconfiguration, not a schedule: %r"
     % r["lrline"][:160])
gate("%d" % (267 * TOK_STEP) in r["lrline"],
     "[rampbound] the line has to name where the warmup actually ends (%d tokens). Got: %r"
     % (267 * TOK_STEP, r["lrline"][:200]))
gate(near(r["lr"][12], p["lr"][12], 0.001),
     "[rampbound] lr must be the ramp alone -- step 12 gives %g, the exit_tokens=144953856 prefix run "
     "gives %g" % (r["lr"][12], p["lr"][12]))
print("[rampbound] exit_tokens=1000 < warmup %d tokens => %s"
      % (267 * TOK_STEP, r["lrline"][:60]))

# ---------------------------------------------------------------- [split]
# One plan, two processes: the lr column must be identical to the fresh 12-step run of the same plan.
plan = 12 * TOK_STEP
s1 = run("split_a", ["warmup_steps=2", "steps=6", "exit_tokens=%d" % plan, "save_every=6"])
s2 = run("split_b", ["steps=6", "exit_tokens=%d" % plan,
                     "resume=%s/ckpt_last.pt" % s1["out"], "warmup_steps=2"])
gate(max(abs(s1["lr"][k] - b["lr"][k]) / LR_INIT for k in range(1, 7)) < 1e-3,
     "[split] session 1 (6 steps) left the fresh 12-step run's lr column: %s vs %s"
     % ([s1["lr"][k] for k in range(1, 7)], [b["lr"][k] for k in range(1, 7)]))
gate(max(abs(b["lr"][k] - s2["lr"][k]) / LR_INIT for k in range(7, 13)) < 1e-3,
     "[split] the resumed session re-derived the schedule instead of continuing it: steps 7-12 are "
     "%s, the fresh run has %s" % ([s2["lr"][k] for k in range(7, 13)], [b["lr"][k] for k in range(7, 13)]))
gate("[lr] cosine completes" in s2["lrline"],
     "[split] the last session of a plan whose horizon it reaches must read as completing: %r"
     % s2["lrline"][:140])
gate("session of a longer plan, this is correct" in s1["lrline"],
     "[split] session 1 IS a session of a longer plan, so its shout has to offer that reading -- "
     "this is the line that would have been a false alarm if the engine clamped: %r" % s1["lrline"][:160])
print("[split] 6 + resume(6) matches a fresh 12 on every lr (max drift < 1e-3 x lr_init)")

for d in ("global", "full", "cut", "prefix", "rampbound", "split_a", "split_b"):
    shutil.rmtree(os.path.join(ROOT, "out_lr_" + d), ignore_errors=True)

if fails:
    sys.exit("%d failing checks" % fails)
print("==== LR SCHEDULE PASS ====")
