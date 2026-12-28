#!/usr/bin/env python3
########################################################################################################
# Minimal Kaggle API client using the new KGAT bearer tokens (the pip `kaggle` CLI only supports
# legacy kaggle.json basic-auth, so it cannot use KGAT_* tokens — this client can).
#
# Auth: env KAGGLE_API_TOKEN (or pass --account 2/3 to use KAGGLE_API_TOKEN_2/_3).
#
# Commands:
#   kg.py whoami
#   kg.py push <owner>/<slug> <script.py> [--title T] [--dataset owner/ds ...] [--no-gpu] [--public]
#   kg.py status <owner>/<slug>
#   kg.py output <owner>/<slug> [-o outdir]           # downloads log + output files
#   kg.py log <owner>/<slug>                          # print run log to stdout
#   kg.py watch <owner>/<slug> [--interval 60]        # poll status until complete/error, then log
########################################################################################################

import os, sys, json, time, argparse, re
import urllib.request, urllib.parse

BASE = "https://www.kaggle.com/api/v1"
TOKEN_FILE = os.path.expanduser(os.environ.get("KGAT_TOKEN_FILE", "~/.kaggle/kgat.env"))


def _file_tokens():
    """Optional per-account token overrides, one VAR=value per line. Kept OUTSIDE the repo so it is
    never committed. Values here take precedence over the environment, which is how a rotated token
    replaces a stale exported one."""
    toks = {}
    try:
        with open(TOKEN_FILE) as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ln.startswith("#") or "=" not in ln:
                    continue
                k, v = ln.split("=", 1)
                toks[k.strip()] = v.strip()
    except FileNotFoundError:
        pass
    return toks


def token(account=1):
    var = "KAGGLE_API_TOKEN" if account == 1 else f"KAGGLE_API_TOKEN_{account}"
    t = _file_tokens().get(var) or os.environ.get(var)
    if not t:
        sys.exit(f"{var} not set (neither in {TOKEN_FILE} nor the environment)")
    return t

def req(path, tok, payload=None, params=None):
    url = f"{BASE}/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(url, data=data, headers={
        "Authorization": f"Bearer {tok}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            body = resp.read().decode()
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code} on {path}: {e.read().decode()[:500]}")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body

def whoami(tok):
    r = req("kernels/list", tok, params={"group": "profile", "pageSize": 1})
    if isinstance(r, list) and r:
        return r[0]["ref"].split("/")[0]
    return None

def cmd_whoami(args, tok):
    print(whoami(tok) or "(no kernels on profile — cannot infer username)")

def cmd_push(args, tok):
    owner, slug = args.ref.split("/")
    src = open(args.script).read()
    payload = {
        "slug": f"{owner}/{slug}",
        "newTitle": args.title or slug,
        "text": src,
        "language": "python",
        "kernelType": "script",
        "isPrivate": not args.public,
        "enableGpu": not args.no_gpu,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": args.dataset or [],
        "kernelDataSources": args.kernel_source or [],
        "competitionDataSources": [],
        "modelDataSources": [],
        "categoryIds": [],
    }
    if args.machine_shape:
        # Kaggle accepts machineShape on kernels/push; the CLI never sends it, so an unpinned
        # GPU kernel silently lands on whatever Kaggle picks (T4 by default, not the P100).
        payload["machineShape"] = args.machine_shape
    r = req("kernels/push", tok, payload=payload)
    print(json.dumps(r, indent=2))
    if isinstance(r, dict) and r.get("error"):
        sys.exit(1)
    print(f"pushed -> https://www.kaggle.com/code/{owner}/{slug}")

def get_status(ref, tok):
    owner, slug = ref.split("/")
    return req("kernels/status", tok, params={"userName": owner, "kernelSlug": slug})

def cmd_status(args, tok):
    print(json.dumps(get_status(args.ref, tok), indent=2))

def get_output(ref, tok):
    owner, slug = ref.split("/")
    return req("kernels/output", tok, params={"userName": owner, "kernelSlug": slug})

def print_log(r):
    log = r.get("logNullable") or r.get("log") or ""
    try:
        for entry in json.loads(log):
            sys.stdout.write(entry.get("data", ""))
    except (json.JSONDecodeError, TypeError):
        print(log)

def cmd_log(args, tok):
    print_log(get_output(args.ref, tok))

def cmd_output(args, tok):
    r = get_output(args.ref, tok)
    os.makedirs(args.outdir, exist_ok=True)
    log_path = os.path.join(args.outdir, "kernel.log")
    with open(log_path, "w") as f:
        old = sys.stdout
        sys.stdout = f
        print_log(r)
        sys.stdout = old
    print(f"log -> {log_path}")
    files = r.get("files") or []
    for fi in files:
        name, url = fi.get("fileName"), fi.get("url")
        if not url:
            continue
        dst = os.path.join(args.outdir, name)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, dst)
    print(f"{len(files)} files -> {args.outdir}")

def cmd_watch(args, tok):
    while True:
        r = get_status(args.ref, tok)
        st = r.get("status")
        print(f"[{time.strftime('%H:%M:%S')}] {st}")
        if st in ("complete", "error", "cancelAcknowledged"):
            if r.get("failureMessage"):
                print("failureMessage:", r["failureMessage"])
            print("---- log tail ----")
            out = get_output(args.ref, tok)
            log = out.get("logNullable") or ""
            try:
                lines = [e.get("data", "") for e in json.loads(log)]
                sys.stdout.write("".join(lines[-80:]))
            except Exception:
                pass
            break
        time.sleep(args.interval)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", type=int, default=1, help="1..3 -> KAGGLE_API_TOKEN[_N]")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("whoami")
    p = sub.add_parser("push"); p.add_argument("ref"); p.add_argument("script")
    p.add_argument("--title"); p.add_argument("--dataset", action="append")
    p.add_argument("--kernel-source", action="append",
                   help="attach another kernel's output as a read-only data source (owner/slug)")
    p.add_argument("--no-gpu", action="store_true"); p.add_argument("--public", action="store_true")
    p.add_argument("--machine-shape", default="",
                   help="e.g. NvidiaTeslaP100 / NvidiaTeslaT4 / NvidiaL4 / NvidiaTeslaV100")
    p = sub.add_parser("status"); p.add_argument("ref")
    p = sub.add_parser("log"); p.add_argument("ref")
    p = sub.add_parser("output"); p.add_argument("ref"); p.add_argument("-o", "--outdir", default="./kernel_out")
    p = sub.add_parser("watch"); p.add_argument("ref"); p.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    tok = token(args.account)
    {"whoami": cmd_whoami, "push": cmd_push, "status": cmd_status,
     "log": cmd_log, "output": cmd_output, "watch": cmd_watch}[args.cmd](args, tok)

if __name__ == "__main__":
    main()
