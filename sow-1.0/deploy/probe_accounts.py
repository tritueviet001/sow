#!/usr/bin/env python3
"""Prove a Kaggle account can actually run a session, before it is trusted with one.

A training session is eight hours of GPU quota. Three things have to be true for it to
work, and none of them are visible from the quota endpoint:

  * the token can push a kernel to that account at all
  * the kernel gets **internet** (Kaggle grants it only to phone-verified accounts, the
    same gate as GPU) — without it the prelude cannot install huggingface_hub, cannot
    download the .bin, and cannot reach the relay repo
  * the Hugging Face token can read the data repo and the relay repo *from inside Kaggle*

This pushes a small CPU kernel per account that checks exactly those and prints its
findings. CPU kernels do not consume GPU quota, so the whole check is nearly free — the
alternative is discovering it by having a 500-minute session die in its first minutes.

    /opt/sow-v1.1/.venv/bin/python /opt/sow-v1.1/deploy/probe_accounts.py \\
        --hf-token-file /root/.sow-hf-token \\
        --data-repo tritueviet/sow-mini-data-v1 \\
        --relay tritueviet/sow-ternary-mini-pretrain-relay
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, "/opt/sow-v1.1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("SOW_DATA_DIR", "/var/lib/sow/data")

PROBE = '''
import json, subprocess, sys, socket
CFG = json.loads(r"""__CFG__""")
ok = True


def say(*a):
    print("[probe]", *a, flush=True)


say("python", sys.version.split()[0])
try:
    socket.create_connection(("huggingface.co", 443), timeout=20).close()
    say("PASS internet: reached huggingface.co:443")
except Exception as e:
    ok = False
    say(f"FAIL internet: {e} — this account is probably not phone-verified, so it gets "
        "neither internet nor GPU")

if ok:
    r = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    say(f"pip install huggingface_hub -> {r}")
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=CFG["hf_token"])
        who = api.whoami()
        say(f"PASS hf token: {who.get('name')} ({who.get('type')})")
        info = api.repo_info(CFG["data_repo"], repo_type="dataset", files_metadata=True)
        sizes = {s.rfilename: (s.size or (s.lfs.size if getattr(s, "lfs", None) else 0))
                 for s in info.siblings}
        got = sizes.get(CFG["bin_path"])
        if got:
            say(f"PASS data repo: {CFG['bin_path']} is {got:,} bytes")
        else:
            ok = False
            say(f"FAIL data repo: {CFG['bin_path']} not in {CFG['data_repo']}")
        p = hf_hub_download(CFG["relay"], "progress.json", repo_type="model",
                            token=CFG["hf_token"])
        say(f"PASS relay repo: progress.json = {open(p).read()[:200]}")
    except Exception as e:
        ok = False
        say(f"FAIL hub: {type(e).__name__}: {e}")

say("VERDICT", "PASS" if ok else "FAIL")
'''


def probe_one(account, cfg, slug, results, timeout_s):
    from app import db, security
    from app.kaggle_client import KaggleClient, KaggleError, normalize_ref
    label = account["label"]
    out = {"label": label, "verdict": "FAIL", "detail": "", "log": ""}
    results[label] = out
    try:
        client = KaggleClient(security.decrypt(account["token_enc"]))
        owner = account["username"] or client.whoami()
        if not owner:
            out["detail"] = "cannot resolve the Kaggle username for this token"
            return
        source = PROBE.replace("__CFG__", json.dumps(cfg))
        resp = client.push_kernel(owner, slug, source, gpu=False, private=True,
                                  internet=True)
        # Kaggle reports the ref as /code/owner/slug; every other endpoint wants owner/slug.
        ref = normalize_ref((resp or {}).get("ref"), fallback=f"{owner}/{slug}")
        out["ref"] = ref
        print(f"[{label}] pushed {ref}", flush=True)
        deadline = time.time() + timeout_s
        status = "unknown"
        while time.time() < deadline:
            time.sleep(15)
            status = (client.kernel_status(*ref.split("/", 1)).get("status")
                      or "unknown").lower()
            print(f"[{label}] {status}", flush=True)
            if status in ("complete", "error", "cancelacknowledged", "cancelled"):
                break
        out["status"] = status
        try:
            log = client.kernel_log(*ref.split("/", 1), tail=80)
        except KaggleError as e:
            log = f"(log unavailable: {e})"
        out["log"] = log
        out["verdict"] = "PASS" if "VERDICT PASS" in log else "FAIL"
        fails = [ln for ln in log.splitlines() if "FAIL" in ln]
        out["detail"] = fails[0][:300] if fails else f"status={status}"
        # Leave nothing behind: a probe notebook on every account is clutter, and the
        # accounts tab lists notebooks newest first.
        try:
            client.delete_kernel(*ref.split("/", 1))
            print(f"[{label}] probe notebook deleted", flush=True)
        except KaggleError as e:
            print(f"[{label}] could not delete the probe notebook: {e}", flush=True)
    except Exception as e:                                       # noqa: BLE001
        out["detail"] = f"{type(e).__name__}: {e}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-token-file", required=True)
    p.add_argument("--data-repo", required=True)
    p.add_argument("--bin-path", default="sow_train_bin/mix/pretrain_211.bin")
    p.add_argument("--relay", required=True)
    p.add_argument("--accounts", default="", help="comma-separated labels; default all enabled")
    p.add_argument("--slug", default="sow-probe")
    p.add_argument("--timeout", type=int, default=420)
    args = p.parse_args()

    from app import db
    db.init()
    rows = db.q("SELECT * FROM kaggle_accounts WHERE enabled=1 ORDER BY id")
    if args.accounts:
        want = {s.strip() for s in args.accounts.split(",") if s.strip()}
        rows = [r for r in rows if r["label"] in want or r["username"] in want]
    if not rows:
        raise SystemExit("no accounts to probe")

    with open(args.hf_token_file, encoding="utf-8") as f:
        hf = f.read().strip()
    cfg = {"hf_token": hf, "data_repo": args.data_repo, "bin_path": args.bin_path,
           "relay": args.relay}

    results, threads = {}, []
    for r in rows:
        t = threading.Thread(target=probe_one,
                             args=(r, cfg, args.slug, results, args.timeout),
                             name=f"probe-{r['label']}")
        t.start()
        threads.append(t)
        time.sleep(2)                    # do not push five kernels in the same instant
    for t in threads:
        t.join()

    print("\n" + "=" * 72)
    for label, out in results.items():
        print(f"{out['verdict']:5s} {label:16s} {out['detail']}")
    print("=" * 72)
    passed = [l for l, o in results.items() if o["verdict"] == "PASS"]
    print(f"usable accounts ({len(passed)}): {', '.join(passed) or 'none'}")
    for label, out in results.items():
        if out["verdict"] != "PASS":
            print(f"\n--- {label} log ---\n{out['log'][-2000:]}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
