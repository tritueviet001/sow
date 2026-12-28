#!/usr/bin/env python3
"""AdamW vs Muon at matched token counts: per-step loss curve, kt/s, VRAM.

Reads out_ab_muon/{adamw,muon}/train_log.csv (step,loss,lr,kt_s,tokens,vram_gb,elapsed_min).
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Bare arm names or paths under out_ab_muon/ both work -- the arm IS the directory name.
ARMS = [os.path.basename(a.rstrip("/")) for a in sys.argv[1:]] or ["adamw", "muon"]


def load(arm):
    p = os.path.join(ROOT, "out_ab_muon", arm, "train_log.csv")
    with open(p) as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("loss")]
    return [(int(r["step"]), float(r["loss"]), float(r["kt_s"]), int(r["tokens"]),
             float(r["vram_gb"]), float(r["elapsed_min"])) for r in rows]


arms = {a: load(a) for a in ARMS if os.path.exists(os.path.join(ROOT, "out_ab_muon", a, "train_log.csv"))}
if not arms:
    sys.exit("no train_log.csv under out_ab_muon/")

print("%-8s %6s %8s %8s %8s %8s %8s" % ("arm", "steps", "first", "last", "min", "kt/s", "vram"))
for a, r in arms.items():
    los = [x[1] for x in r]
    print("%-8s %6d %8.4f %8.4f %8.4f %8.3f %8.3f"
          % (a, len(r), los[0], los[-1], min(los),
             sum(x[2] for x in r[len(r) // 10:]) / max(1, len(r) - len(r) // 10),
             max(x[4] for x in r)))

base = ARMS[0] if ARMS[0] in arms else list(arms)[0]
print("\nloss at matched steps (%s relative to %s, negative = better):" % ("/".join(arms), base))
marks = [10, 25, 50, 75, 100, 150, 200, 250, 300]
hdr = "  %6s" % "step" + "".join("%12s" % a for a in arms) + "%14s" % "delta"
print(hdr)
for m in marks:
    vals = {}
    for a, r in arms.items():
        vals[a] = next((x[1] for x in r if x[0] == m), None)
    if vals.get(base) is None or any(v is None for v in vals.values()):
        continue
    line = "  %6d" % m + "".join("%12.4f" % vals[a] for a in arms)
    others = [v for a, v in vals.items() if a != base]
    line += "%14s" % (" ".join("%+.4f" % (o - vals[base]) for o in others))
    print(line)

# How many steps each arm needs to reach the other arm's best loss.
if len(arms) > 1:
    for a, r in arms.items():
        tgt = min(v[1] for b, rr in arms.items() if b != a for v in rr)
        hit = next((x[0] for x in r if x[1] <= tgt), None)
        print("%s reaches %.4f at step %s (%s tokens)"
              % (a, tgt, hit if hit else ">%d" % len(r),
                 "{:,}".format(hit * r[-1][3] // r[-1][0]) if hit else "-"))
