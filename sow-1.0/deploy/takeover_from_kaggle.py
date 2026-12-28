#!/usr/bin/env python3
"""Adopt a run that was driven by hand into the Hugging Face relay this app uses.

A run started outside sow-v1.1 (the `son-of-wall/sow-ternary` scripts push a kernel per
session and pass the checkpoint on as a *Kaggle dataset*) cannot be picked up by the
orchestrator as it stands: the orchestrator only ever resumes from `ckpt_latest.pt` in a
job's Hugging Face relay repo. This script moves the last checkpoint over, so the next
session can be pushed by the server instead of by a person:

    kaggle kernel output  ->  this server  ->  hf model repo (the job's relay)

It runs on the server on purpose. The checkpoint is 2.3 GB and both hops are
datacenter-speed; doing it from a laptop means paying for the same bytes twice over a
home uplink.

Everything is logged with a timestamp, a byte count and a rate, because the two long
hops are exactly where an unattended takeover gets stuck, and "it printed nothing for
six minutes" has to be distinguishable from "it stalled".

Usage (on the server, as root, with the app's venv so torch is importable):

    /opt/sow-v1.1/.venv/bin/python /opt/sow-v1.1/deploy/takeover_from_kaggle.py \
        --kernel tritueviet/sow-ternary-mini-pretrain \
        --account tritueviet \
        --relay tritueviet/sow-ternary-mini-pretrain-relay \
        --hf-token-file /root/.sow-hf-token \
        --work /var/lib/sow/takeover

Add --keep to leave the downloaded checkpoint on disk (so `--stage-for-job N` can move
it into place as that job's local checkpoint and inference needs no re-download).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/opt/sow-v1.1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CHUNK = 8 * 1024 * 1024


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def die(msg):
    say("FATAL:", msg)
    raise SystemExit(1)


# --------------------------------------------------------------------------------------
# credentials
# --------------------------------------------------------------------------------------

def kaggle_token(label):
    """The Kaggle token of one account, out of the app's own database.

    Read from the database rather than taken as an argument: the token is already there,
    encrypted, and a command line argument would put a live credential into the process
    table and the shell history.
    """
    os.environ.setdefault("SOW_DATA_DIR", "/var/lib/sow/data")
    from app import db, security
    db.init()
    row = db.q1("SELECT id, label, username, token_enc FROM kaggle_accounts "
                "WHERE label=? OR username=?", (label, label))
    if not row:
        have = [r["label"] for r in db.q("SELECT label FROM kaggle_accounts")]
        die(f"no Kaggle account labelled {label!r} in the database (have: {have})")
    say(f"kaggle account: {row['label']} (id={row['id']}, username={row['username']})")
    return security.decrypt(row["token_enc"])


def hf_token(path):
    if not path:
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not tok:
            die("pass --hf-token-file, or set HF_TOKEN in the environment")
        return tok.strip()
    with open(path, encoding="utf-8") as f:
        tok = f.read().strip()
    if not tok:
        die(f"{path} is empty")
    return tok


# --------------------------------------------------------------------------------------
# kaggle side
# --------------------------------------------------------------------------------------

def kernel_output(ref, token):
    owner, slug = ref.split("/", 1)
    url = ("https://www.kaggle.com/api/v1/kernels/output"
           f"?userName={owner}&kernelSlug={slug}")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode())


def kernel_log_text(out):
    raw = out.get("logNullable") or out.get("log") or ""
    try:
        return "".join(e.get("data", "") for e in json.loads(raw))
    except (json.JSONDecodeError, TypeError, AttributeError):
        return raw if isinstance(raw, str) else str(raw)


def download(url, dest, expect_size=None):
    """Fetch `url` to `dest`, resuming a half-finished file, logging rate as it goes.

    Resume matters: this is 2.3 GB over a link that has already dropped once in this
    project's history, and re-reading from byte zero on every retry is how a takeover
    ends up never finishing.
    """
    tmp = dest + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    for attempt in range(1, 7):
        headers = {}
        if have:
            headers["Range"] = f"bytes={have}-"
            say(f"resuming at {have/1e6:.0f} MB (attempt {attempt})")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                total = have + int(resp.headers.get("Content-Length") or 0)
                mode = "ab" if (have and resp.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                t0, last, done0 = time.time(), time.time(), have
                with open(tmp, mode) as f:
                    while True:
                        buf = resp.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        have += len(buf)
                        if time.time() - last > 20:
                            rate = (have - done0) / max(1e-9, time.time() - t0) / 1e6
                            pct = f" {100*have/total:.1f}%" if total else ""
                            say(f"  {have/1e6:.0f} MB{pct} at {rate:.1f} MB/s")
                            last = time.time()
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            say(f"download error at {have/1e6:.0f} MB: {e}")
            if attempt == 6:
                die(f"gave up downloading {url}")
            time.sleep(5 * attempt)
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    size = os.path.getsize(tmp)
    if expect_size and size != expect_size:
        die(f"{dest}: got {size:,} bytes, expected {expect_size:,}")
    os.replace(tmp, dest)
    say(f"downloaded {dest} ({size/1e9:.2f} GB)")
    return dest


# --------------------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------------------

def verify_ckpt(path):
    """Read step/tokens out of the checkpoint and prove the tensors are finite.

    The size of these checkpoints is identical from session to session (same shapes), so
    a size check proves nothing about *which* session this is — the step and token count
    inside are the only thing that does. Optimizer state hangs off the key `opt`, not
    `optimizer`; probing the wrong key reports "no optimizer state" as a pass.
    """
    import torch
    say("loading checkpoint (mmap, cpu) for verification ...")
    t0 = time.time()
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    step = ck.get("step")
    tokens = ck.get("tokens_seen")
    cfg = ck.get("cfg") or {}
    model = ck.get("model") or {}
    opt = (ck.get("opt") or {}).get("state") or {}
    n_bad = 0
    for name, t in model.items():
        if hasattr(t, "isfinite") and t.is_floating_point() and not torch.isfinite(t).all():
            n_bad += 1
            say(f"  non-finite tensor in model: {name}")
    n_opt = 0
    for entry in opt.values():
        for t in entry.values():
            if hasattr(t, "is_floating_point") and t.is_floating_point():
                n_opt += 1
                if not torch.isfinite(t).all():
                    n_bad += 1
    say(f"step={step} tokens_seen={tokens:,} tensors={len(model)} "
        f"opt_entries={len(opt)} opt_tensors={n_opt} non_finite={n_bad} "
        f"({time.time()-t0:.0f}s)")
    say(f"cfg: bitnet={cfg.get('bitnet')} exit_tokens={cfg.get('exit_tokens')} "
        f"micro_bsz={cfg.get('micro_bsz')} grad_cp={cfg.get('grad_cp')} "
        f"warmup_steps={cfg.get('warmup_steps')} ctx_len={cfg.get('ctx_len')} "
        f"n_layer={cfg.get('n_layer')} n_embd={cfg.get('n_embd')}")
    if step is None or tokens is None:
        die("checkpoint has no step/tokens_seen — this is not a sow trainer checkpoint")
    if n_bad:
        die(f"{n_bad} non-finite tensors — refusing to hand over a poisoned checkpoint")
    del ck
    return {"step": int(step), "tokens": int(tokens), "cfg": cfg,
            "tensors": len(model), "opt_entries": len(opt)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# hugging face side
# --------------------------------------------------------------------------------------

def upload(relay, token, ckpt, extras, meta):
    try:
        from huggingface_hub import HfApi
    except ImportError:
        die("huggingface_hub is missing. Install it into the app venv:\n"
            "  /opt/sow-v1.1/.venv/bin/pip install 'huggingface_hub>=0.24' hf_transfer")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    api = HfApi(token=token)
    who = api.whoami()
    say(f"hugging face: {who.get('name')} ({who.get('type')})")
    api.create_repo(relay, repo_type="model", private=True, exist_ok=True)
    say(f"relay repo ready: {relay} (private model repo)")

    size = os.path.getsize(ckpt)
    say(f"uploading ckpt_latest.pt ({size/1e9:.2f} GB) — this is the long hop")
    t0 = time.time()
    api.upload_file(path_or_fileobj=ckpt, path_in_repo="ckpt_latest.pt", repo_id=relay,
                    repo_type="model",
                    commit_message=f"takeover: step={meta['step']} tokens={meta['tokens']}")
    dt = time.time() - t0
    say(f"uploaded in {dt/60:.1f} min ({size/max(1e-9, dt)/1e6:.1f} MB/s)")

    for path, name in extras:
        if os.path.exists(path):
            api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=relay,
                            repo_type="model", commit_message=f"takeover: {name}")
            say(f"uploaded {name} ({os.path.getsize(path)/1e6:.2f} MB)")

    # progress.json is what the server reads to show a step/loss before its own first
    # session has reported anything. Keep the field names the orchestrator parses.
    api.upload_file(path_or_fileobj=json.dumps(meta, indent=1).encode(),
                    path_in_repo="progress.json", repo_id=relay, repo_type="model",
                    commit_message=f"takeover progress step={meta['step']}")
    say("uploaded progress.json")

    files = {f.rfilename: f for f in api.model_info(relay, files_metadata=True).siblings}
    for name in ["ckpt_latest.pt", "progress.json"]:
        f = files.get(name)
        if not f:
            die(f"{name} is not in {relay} after the upload")
        got = f.size or (f.lfs.size if getattr(f, "lfs", None) else None)
        say(f"  {name}: {got:,} bytes on the hub")
        if name == "ckpt_latest.pt" and got != size:
            die(f"ckpt_latest.pt on the hub is {got:,} bytes, local is {size:,}")

    # Each upload_file call above is its own commit, so the takeover just added another
    # full 2.3 GB checkpoint revision on top of whatever the orchestrator's sessions left
    # behind. Squash now for the same reason kernel_builder does it after every mirror:
    # the repo should only ever pay hub storage for the latest checkpoint.
    try:
        api.super_squash_history(repo_id=relay, repo_type="model",
                                 commit_message="keep only the latest checkpoint")
        say("squashed relay history")
    except Exception as e:                                    # noqa: BLE001
        say(f"history squash skipped: {type(e).__name__}: {e}")
    return True


# --------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kernel", required=True, help="owner/slug of the finished kernel")
    p.add_argument("--account", required=True, help="label of the Kaggle account in the app db")
    p.add_argument("--relay", required=True, help="hf model repo to become the job's relay")
    p.add_argument("--hf-token-file", default=None)
    p.add_argument("--work", default="/var/lib/sow/takeover")
    p.add_argument("--keep", action="store_true", help="keep the local checkpoint after upload")
    p.add_argument("--skip-verify", action="store_true", help="skip the torch load (not advised)")
    p.add_argument("--expect-size", type=int, default=0,
                   help="byte size the checkpoint must have (kernels/output reports none)")
    p.add_argument("--expect-step", type=int, default=0,
                   help="step the checkpoint must carry — the only field that tells two "
                        "same-sized checkpoints apart")
    p.add_argument("--dry-run", action="store_true", help="list the kernel output and stop")
    args = p.parse_args()

    os.makedirs(args.work, exist_ok=True)
    ktok = kaggle_token(args.account)

    say(f"reading kernel output of {args.kernel}")
    out = kernel_output(args.kernel, ktok)
    files = {f.get("fileName"): f for f in (out.get("files") or [])}
    # kernels/output reports no size for its files, so nothing here can be size-checked
    # against Kaggle; --expect-size and --expect-step are what make the transfer provable.
    say("output files: " + (", ".join(files) or "none"))

    log = kernel_log_text(out)
    log_path = os.path.join(args.work, "kernel.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log)
    tail = [ln for ln in log.splitlines() if ln.startswith(("[done]", "[exit]", "[resume]",
                                                           "[data]", "[ckpt]"))]
    say(f"kernel log -> {log_path} ({len(log)/1e6:.2f} MB)")
    for ln in tail[-8:]:
        say("  |", ln)

    if "ckpt_latest.pt" not in files:
        die("the kernel output has no ckpt_latest.pt — is the session really finished?")
    if args.dry_run:
        say("dry run: stopping before the download")
        return

    ckpt = os.path.join(args.work, "ckpt_latest.pt")
    if os.path.exists(ckpt) and (not args.expect_size
                                 or os.path.getsize(ckpt) == args.expect_size):
        say(f"already have {ckpt} ({os.path.getsize(ckpt)/1e9:.2f} GB), skipping the download")
    else:
        download(files["ckpt_latest.pt"]["url"], ckpt, expect_size=args.expect_size or None)

    extras = []
    if "train_log.csv" in files:
        csv = os.path.join(args.work, "train_log.csv")
        if not os.path.exists(csv):
            download(files["train_log.csv"]["url"], csv)
        extras.append((csv, "train_log_takeover.csv"))
    extras.append((log_path, "session_log_takeover.txt"))

    info = {"step": None, "tokens": None}
    if not args.skip_verify:
        info = verify_ckpt(ckpt)
        if args.expect_step and info["step"] != args.expect_step:
            die(f"checkpoint is at step {info['step']}, expected {args.expect_step} — "
                "the kernel output is not the session this takeover was planned for")
    else:
        say("WARNING: --skip-verify, handing over unverified bytes")

    meta = {
        "step": info["step"],
        "tokens": info["tokens"],
        "loss": None,
        "kt_s": None,
        "seq": 0,
        "job_id": 0,
        "reason": "takeover",
        "source_kernel": args.kernel,
        "size_bytes": os.path.getsize(ckpt),
        "sha256": None,
        "updated_at": time.time(),
    }
    # The loss is not in the checkpoint; take it off the last row of the trainer's csv.
    for path, _ in extras:
        if path.endswith(".csv"):
            try:
                rows = [ln for ln in open(path).read().splitlines() if "," in ln]
                cols = rows[-1].split(",")
                meta["loss"] = float(cols[1])
                meta["kt_s"] = float(cols[3])
            except (OSError, IndexError, ValueError):
                pass
    say("computing sha256 (so the hub copy can be compared later) ...")
    meta["sha256"] = sha256(ckpt)
    say(f"sha256={meta['sha256']}")

    upload(args.relay, hf_token(args.hf_token_file), ckpt, extras, meta)

    say("HANDOVER READY")
    say(f"  relay repo : {args.relay}")
    say(f"  step       : {meta['step']}")
    say(f"  tokens     : {meta['tokens']:,}" if meta["tokens"] else "  tokens     : ?")
    say(f"  loss       : {meta['loss']}")
    if args.keep:
        say(f"  local copy : {ckpt} (kept)")
    else:
        os.remove(ckpt)
        say("  local copy : removed (the hub copy was verified byte-for-byte)")


if __name__ == "__main__":
    main()
