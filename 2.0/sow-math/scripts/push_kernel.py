#!/usr/bin/env python3
########################################################################################################
# Push sow_math_train.py to Kaggle as a script kernel, rewriting the CFG block first.
# Kaggle script kernels run with NO argv, so per-run config is baked into the file.
#
# Usage:
#   push_kernel.py --account 1 --slug sow-math-bench \
#       --dataset vutuong123/sow-math-add8m-data [--dataset vutuong123/sow-math-ckpt] \
#       smoke=True bench_bsz=8,12,16,24 bench_grad_cp=1,0 resume=none
#
# Any trailing key=value pairs override CFG entries (values are Python literals).
########################################################################################################

import os, re, sys, argparse, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "sow_math_train.py")
KG = os.path.join(HERE, "kg.py")


def rewrite_cfg(src, overrides):
    def sub_one(m):
        key = m.group(1)
        if key in overrides:
            return f"    {key}={overrides.pop(key)},"
        return m.group(0)
    lines = src.split("\n")
    out, in_cfg = [], False
    for ln in lines:
        if ln.startswith("CFG = dict("):
            in_cfg = True
        if in_cfg:
            ln = re.sub(r"^    (\w+)=.*?,\s*(#.*)?$", sub_one, ln)
            if ln.startswith(")"):
                in_cfg = False
        out.append(ln)
    if overrides:
        sys.exit(f"unknown CFG keys: {list(overrides)}")
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", type=int, default=1)
    ap.add_argument("--slug", default="sow-math-train")
    ap.add_argument("--script", default=TRAIN, help="trainer to push (default sow_math_train.py)")
    ap.add_argument("--owner", default="", help="default: whoami of the account")
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--machine-shape", default="",
                    help="pin the GPU: NvidiaTeslaP100 / NvidiaTeslaT4 / NvidiaL4 / NvidiaTeslaV100 "
                         "(default: let Kaggle pick, which is T4)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("overrides", nargs="*", help="key=value CFG overrides")
    args = ap.parse_args()

    overrides = {}
    for kv in args.overrides:
        k, v = kv.split("=", 1)
        overrides[k] = repr(v) if not re.fullmatch(r"-?\d+\.?\d*(e-?\d+)?|True|False", v) else v

    src = rewrite_cfg(open(args.script).read(), overrides)

    owner = args.owner
    if not owner:
        owner = subprocess.check_output(
            [sys.executable, KG, "--account", str(args.account), "whoami"]).decode().strip()
    ref = f"{owner}/{args.slug}"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
        tmp = f.name
    print(f"[push] {ref} (account {args.account}), datasets={args.dataset}")
    for ln in src.split("\n"):
        if re.match(r"^    \w+=", ln):
            print("   ", ln.strip())
        if ln.startswith(")"):
            break
    if args.dry_run:
        print(f"[dry-run] script at {tmp}")
        return
    cmd = [sys.executable, KG, "--account", str(args.account), "push", ref, tmp,
           "--title", args.slug]
    for d in args.dataset:
        cmd += ["--dataset", d]
    if args.machine_shape:
        cmd += ["--machine-shape", args.machine_shape]
    subprocess.run(cmd, check=True)
    os.unlink(tmp)

if __name__ == "__main__":
    main()
