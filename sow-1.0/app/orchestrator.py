"""Runs a training job across several Kaggle accounts, one session at a time.

A job is a long training run chopped into Kaggle-sized pieces. Each piece is a script
kernel pushed to whichever account still has free GPU quota; the checkpoint travels
between pieces through a Hugging Face model repo, written by the kernel's own watchdog
(see kernel_builder). The loop here does three things on every tick:

  * poll the session that is in flight and record its step/loss
  * when it ends, pick the next account with quota and push the next session
  * keep exactly one checkpoint per job on the server's disk, for inference

Everything is driven off the database, so a restart of the web server picks a running
job back up where it left off rather than losing track of a live Kaggle session.
"""
import json
import os
import re
import threading
import time
import traceback
import urllib.error
import urllib.request

from . import config, db, hf_client, kernel_builder, logging_setup, security
from .kaggle_client import KaggleClient, KaggleError, normalize_ref

log = logging_setup.get("orch")

_thread = None
_wake = threading.Event()
_stop = threading.Event()

# Serialises checkpoint downloads: the tick and the manual endpoint write the same
# .part file, and two writers would interleave into a corrupt checkpoint.
DOWNLOAD_LOCK = threading.RLock()

# One lock per job. The background loop and the manual /tick endpoint both call
# tick_job, and running them at once double-polled, double-logged and could push two
# sessions for the same job.
_JOB_LOCKS = {}
_JOB_LOCKS_GUARD = threading.Lock()


def job_lock(job_id):
    with _JOB_LOCKS_GUARD:
        return _JOB_LOCKS.setdefault(job_id, threading.Lock())

TERMINAL = ("complete", "error", "cancelacknowledged", "cancelled", "cancelrequested")
_TERMINAL_SQL = ",".join("?" * len(TERMINAL))

# `step 1234 loss 3.9012 lr 6.00e-04 5.21 kt/s tokens 12.3M vram 15.1GB elapsed 42.0min`
STEP_RE = re.compile(
    r"step\s+(\d+)\s+loss\s+([\d.]+)\s+lr\s+\S+\s+([\d.]+)\s+kt/s\s+tokens\s+([\d.]+)M")

# `[done] steps=315420 tokens=1,937,987,019 elapsed=498.2min avg=64.10kt/s`, printed once
# as the trainer leaves. The step lines above round the token count down to 0.1M and only
# appear every 20 steps, so the count taken from them is always a little short of the
# budget it gets compared against — this line is the exact total, so prefer it.
DONE_RE = re.compile(r"^\[done\] steps=(\d+) tokens=([\d,]+)", re.M)

# `[exit] reached exit_tokens=1,937,987,019` — the trainer saying it stopped because the
# job's token budget is spent, not because the session ran out of time. The one
# unambiguous "this run is over" signal there is.
BUDGET_RE = re.compile(r"^\[exit\] reached exit_tokens=", re.M)

# Lines in a kernel's own log that mean something went wrong. Surfaced as job_log
# warnings so an operator sees them without opening the kernel log by hand.
TROUBLE_RE = re.compile(
    r"^\s*(FATAL|Traceback \(most recent call last\)|\[sow\] SESSION CRASHED|"
    r"\[resume\] FATAL|\[data\] FATAL|torch\.OutOfMemoryError|"
    r"[A-Za-z_.]*Error: |RuntimeError|OutOfMemoryError)", re.M)

# What the loop last did, for /api/orchestrator: a "running: true" that has not actually
# ticked for two hours is worse than no status at all.
_TICK = {"last_start": None, "last_end": None, "last_error": None, "count": 0,
         "jobs_seen": 0, "duration_s": None}


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------

def account_client(row):
    return KaggleClient(security.decrypt(row["token_enc"]))


def hf_token_for(job):
    r = db.q1("SELECT token_enc FROM hf_tokens WHERE id=?", (job["hf_token_id"],))
    if not r:
        raise RuntimeError(f"job {job['id']}: its Hugging Face token has been deleted")
    return security.decrypt(r["token_enc"])


def slug_for(job):
    return f"sow-job{job['id']}-{job['trainer']}"[:60]


def parse_progress(log_text):
    """Last `step ...` line the trainer printed, as (step, loss, kt_s, tokens)."""
    last = None
    for m in STEP_RE.finditer(log_text or ""):
        last = m
    if not last:
        return None
    return {
        "step": int(last.group(1)),
        "loss": float(last.group(2)),
        "kt_s": float(last.group(3)),
        "tokens": int(float(last.group(4)) * 1e6),
    }


def parse_final(log_text):
    """The exact step and token totals from the trainer's `[done]` line, if it got there.

    Nothing else the server can read is exact: a step line rounds the token count to 0.1M
    and is printed every 20 steps, so a run that stops precisely at its token budget still
    reports a number below it. Comparing that number against exit_tokens is what kept this
    job launching sessions after it had finished.
    """
    last = None
    for m in DONE_RE.finditer(log_text or ""):
        last = m
    if not last:
        return None
    return {"step": int(last.group(1)), "tokens": int(last.group(2).replace(",", ""))}


def refresh_quota(acct_row, client=None):
    """Re-read one account's GPU quota and write it back. Returns hours still free."""
    try:
        c = client or account_client(acct_row)
        q = c.quota()
        user = acct_row["username"] or c.whoami()
        db.ex("UPDATE kaggle_accounts SET username=COALESCE(?,username), gpu_used_s=?, "
              "gpu_total_s=?, quota_reset=?, last_sync=?, last_error=NULL WHERE id=?",
              (user, q["gpu_used_s"], q["gpu_total_s"], q["refresh_time"], time.time(),
               acct_row["id"]))
        return max(0.0, (q["gpu_total_s"] - q["gpu_used_s"] - q["gpu_reserved_s"]) / 3600.0)
    except Exception as e:                                        # noqa: BLE001
        log.warning("account %s (%s): quota read failed: %s: %s", acct_row["id"],
                    acct_row["label"], type(e).__name__, e)
        db.ex("UPDATE kaggle_accounts SET last_sync=?, last_error=? WHERE id=?",
              (time.time(), str(e)[:400], acct_row["id"]))
        return -1.0


def free_gpu_hours(acct_row):
    if acct_row["gpu_total_s"] is None:
        return None
    return max(0.0, (acct_row["gpu_total_s"] - (acct_row["gpu_used_s"] or 0)) / 3600.0)


# --------------------------------------------------------------------------------------
# checkpoint bookkeeping
# --------------------------------------------------------------------------------------

def ckpt_path(job_id):
    return os.path.join(config.CKPT_DIR, f"job{job_id}_ckpt_latest.pt")


def download_checkpoint(job, note=""):
    """Pull the relay checkpoint down for local inference, replacing the previous one.

    Only the newest file per job is kept: these are 0.8-4.6 GB each and the spec asks for
    exactly one. The bytes land in a .part file that is renamed into place at the end, so
    an interrupted download never replaces a good checkpoint with a truncated one, and the
    whole sequence is serialised because the tick and the manual endpoint share the path.

    Progress is logged every 30 seconds. On a 1.6 GB box over a link that manages 10 MB/s
    this takes four minutes, and four silent minutes is indistinguishable from a hang.
    """
    token = hf_token_for(job)
    url = hf_client.resolve_url(job["ckpt_repo"], "ckpt_latest.pt", repo_type="model")
    dest = ckpt_path(job["id"])
    tmp = dest + ".part"

    with DOWNLOAD_LOCK:
        db.log_job(job["id"], f"downloading checkpoint from {job['ckpt_repo']} {note}".strip(),
                   source="ckpt")
        t0 = time.time()
        got = 0
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length") or 0)
                last = time.time()
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if time.time() - last > 30:
                        rate = got / max(1e-9, time.time() - t0) / 1e6
                        pct = f" ({100 * got / total:.0f}%)" if total else ""
                        db.log_job(job["id"],
                                   f"checkpoint download {got/1e9:.2f} GB{pct} "
                                   f"at {rate:.1f} MB/s", source="ckpt")
                        last = time.time()
            if total and got != total:
                raise IOError(f"short read: {got:,} of {total:,} bytes")
        except urllib.error.HTTPError as e:
            _unlink(tmp)
            if e.code == 404:
                db.log_job(job["id"], "no ckpt_latest.pt in the relay repo yet", "warn",
                           source="ckpt")
                return None
            db.log_job(job["id"], f"checkpoint download failed: HTTP {e.code} {e.reason}",
                       "error", source="ckpt")
            raise
        except Exception as e:                                    # noqa: BLE001
            _unlink(tmp)
            db.log_job(job["id"], f"checkpoint download failed after {got/1e9:.2f} GB: "
                                  f"{type(e).__name__}: {e}", "error", source="ckpt")
            raise
        os.replace(tmp, dest)
        size = os.path.getsize(dest)
        dt = time.time() - t0

        prog = fetch_progress_json(job) or {}
        # One row per job: the previous checkpoint's file has just been overwritten, so
        # leaving its row behind would point inference at bytes that no longer exist.
        db.ex("DELETE FROM checkpoints WHERE job_id=?", (job["id"],))
        db.ex("INSERT INTO checkpoints(job_id, session_id, trainer, path, step, tokens, "
              "size_bytes, created_at) VALUES(?,?,?,?,?,?,?,?)",
              (job["id"], None, job["trainer"], dest, prog.get("step"), prog.get("tokens"),
               size, time.time()))
        db.log_job(job["id"], f"checkpoint on disk: {size/1e9:.2f} GB step={prog.get('step')} "
                              f"in {dt/60:.1f} min ({size/max(1e-9, dt)/1e6:.1f} MB/s)",
                   source="ckpt")
        return dest


def _unlink(path):
    if os.path.exists(path):
        os.remove(path)


def download_checkpoint_async(job, note=""):
    """Fetch the checkpoint on a worker thread.

    These are 0.8-4.6 GB and can take minutes. Doing it inline blocked the tick loop for
    every other job, and blocked the manual /tick request until the browser gave up.
    """
    def run():
        try:
            download_checkpoint(job, note)
        except Exception as e:                                    # noqa: BLE001
            log.exception("job %s: checkpoint download failed", job["id"])
            db.log_job(job["id"], f"checkpoint download failed: {type(e).__name__}: {e}",
                       "warn", source="ckpt")

    threading.Thread(target=run, name=f"sow-ckpt-{job['id']}", daemon=True).start()


def fetch_relay(job, path, timeout=30, max_bytes=400_000):
    """Read one small file out of the job's relay repo. Returns bytes or None.

    Used for progress.json and session_tail.log: the two files the kernel writes so a
    running session is not a black box. A miss is normal (the kernel has not pushed yet),
    so a 404 is quiet; anything else is logged, because "the UI shows no progress" and
    "the token lost access to the repo" must not look the same.
    """
    try:
        token = hf_token_for(job)
        url = hf_client.resolve_url(job["ckpt_repo"], path, repo_type="model")
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(max_bytes)
    except urllib.error.HTTPError as e:
        if e.code not in (404, 403):
            log.warning("job %s: relay read %s failed: HTTP %s", job["id"], path, e.code)
        return None
    except Exception as e:                                        # noqa: BLE001
        log.warning("job %s: relay read %s failed: %s: %s", job["id"], path,
                    type(e).__name__, e)
        return None


def fetch_progress_json(job):
    raw = fetch_relay(job, "progress.json")
    if not raw:
        return None
    try:
        return json.loads(raw.decode())
    except (ValueError, UnicodeDecodeError):
        log.warning("job %s: progress.json in %s is not json", job["id"], job["ckpt_repo"])
        return None


def fetch_session_tail(job):
    raw = fetch_relay(job, "session_tail.log", max_bytes=200_000)
    return raw.decode("utf-8", "replace") if raw else None


# --------------------------------------------------------------------------------------
# session launching
# --------------------------------------------------------------------------------------

def session_hours(job):
    """GPU hours the next session of this job will ask for."""
    budget = json.loads(job["cfg_overrides"] or "{}").get("time_budget_min") or 500
    return min(int(budget), config.KAGGLE_SESSION_MAX_MIN) / 60.0


def session_budget_min(job, free_hours):
    """How long the next session may train on an account with `free_hours` of quota left.

    The trainer self-exits at this, and self-exiting is the whole game: a session Kaggle
    cuts off at the quota line dies mid-step with no epilogue, losing everything since the
    last mirror. So the budget asked for is never more than what the account can pay for,
    minus what the prelude spends before step 1.
    """
    want = min(int(json.loads(job["cfg_overrides"] or "{}").get("time_budget_min") or 500),
               config.KAGGLE_SESSION_MAX_MIN)
    if free_hours is None or free_hours < 0:
        return want
    return max(1, min(want, int(free_hours * 60) - config.SESSION_SETUP_MIN))


def pick_account(job, exclude_ids=()):
    """The account to run the next session on, and the GPU hours it has free.

    Accounts are taken in turn, starting after the one the previous session used, so a
    job spreads over its accounts rather than draining the first one. An account that can
    pay for the whole session is always preferred; when none can, the one with the most
    quota left runs a session shortened to fit it (see session_budget_min).

    What must not happen is a session that outlives its account's quota: Kaggle cuts it
    off mid-step with no epilogue, and everything since the last mirror is gone along with
    the quota that produced it. A short session that ends on its own terms keeps its work
    — the trainer saves and the epilogue mirrors before it exits — so half an hour of
    quota is worth having, and only quota too small to get past the prelude is not.
    """
    ids = json.loads(job["account_ids"])
    if not ids:
        return None, "the job has no Kaggle accounts attached", None

    full = session_hours(job) + config.SESSION_SETUP_MIN / 60.0
    floor = config.MIN_GPU_HOURS_TO_START

    last = db.q1("SELECT account_id FROM job_sessions WHERE job_id=? ORDER BY seq DESC LIMIT 1",
                 (job["id"],))
    start = 0
    if last and last["account_id"] in ids:
        start = ids.index(last["account_id"]) + 1
    order = ids[start:] + ids[:start]

    tried, short = [], []
    for aid in order:
        if aid in exclude_ids:
            continue
        row = db.q1("SELECT * FROM kaggle_accounts WHERE id=? AND enabled=1", (aid,))
        if not row:
            tried.append(f"#{aid}: disabled or deleted")
            continue
        free = refresh_quota(row)
        if free < 0:
            tried.append(f"{row['label']}: {(row['last_error'] or 'unreachable')[:60]}")
            continue
        if free >= full:
            db.log_job(job["id"], f"picked {row['label']}: {free:.1f}h GPU free, "
                                  f"session needs {full:.1f}h", source="tick")
            return db.q1("SELECT * FROM kaggle_accounts WHERE id=?", (aid,)), None, free
        if free >= floor:
            short.append((free, aid, row["label"]))
        else:
            tried.append(f"{row['label']}: {60 * free:.0f} min free, needs {60 * floor:.0f}"
                         + (f", resets {row['quota_reset'][:10]}" if row["quota_reset"] else ""))

    # Nobody can pay for a whole session, so run a short one on whoever has the most left
    # rather than leaving five part-used accounts idle until the weekly reset.
    if short:
        free, aid, label = max(short)
        db.log_job(job["id"], f"picked {label}: {60 * free:.0f} min GPU free, not the "
                              f"{full:.1f}h a whole session wants — running a "
                              f"{session_budget_min(job, free)} min session instead",
                   "warn", source="tick")
        return db.q1("SELECT * FROM kaggle_accounts WHERE id=?", (aid,)), None, free
    return None, (f"no account has the {60 * floor:.0f} min of GPU quota a session needs — "
                  + "; ".join(tried or ["all disabled"])), None


def launch_session(job, account, free_hours=None):
    """Build and push the next kernel for `job` onto `account`."""
    script = db.q1("SELECT * FROM scripts WHERE id=?", (job["script_id"],))
    if not script:
        raise RuntimeError("the job's training script has been deleted")
    src = db.q1("SELECT * FROM datasources WHERE id=?", (job["datasource_id"],))
    if not src:
        raise RuntimeError("the job's dataset has been deleted")

    client = account_client(account)
    owner = account["username"] or client.whoami()
    if not owner:
        raise RuntimeError(f"cannot resolve the Kaggle username for {account['label']} — "
                           "set it by hand on the Accounts tab")
    if owner != account["username"]:
        db.ex("UPDATE kaggle_accounts SET username=? WHERE id=?", (owner, account["id"]))

    seq = (db.q1("SELECT COALESCE(MAX(seq),0) s FROM job_sessions WHERE job_id=?",
                 (job["id"],))["s"] or 0) + 1
    slug = slug_for(job)
    ref = f"{owner}/{slug}"

    token = hf_token_for(job)
    # Created public, and that is a storage decision rather than a sharing one. Every
    # mirror push adds a whole 2.29 GB LFS version to the repo's history and squashing
    # does not hand that space back straight away, so a relay grows by gigabytes an hour
    # however small its working tree looks: the SFT run's reached 20.6 GB after eight
    # pushes, the pretrain run's ended at 59.6 GB for one 2.29 GB file. Private repos
    # charge that against the account's private-storage quota and the run dies when the
    # quota runs out; public ones do not. Nothing secret goes in — the checkpoint,
    # progress.json, train_log.csv and the tail of the kernel's stdout. The tokens live
    # in the notebook, and the notebook stays private.
    hf_client.create_repo(job["ckpt_repo"], token, repo_type="model", private=False)

    overrides = json.loads(job["cfg_overrides"] or "{}")
    # Never let a real run go out as a smoke test: a smoke run skips save_ckpt entirely,
    # so the session would burn GPU hours and relay nothing.
    overrides.setdefault("smoke", False)
    overrides.setdefault("time_budget_min", 500)
    if int(overrides["time_budget_min"]) > config.KAGGLE_SESSION_MAX_MIN:
        db.log_job(job["id"], f"time_budget_min {overrides['time_budget_min']} exceeds the "
                              f"Kaggle session ceiling; clamped to "
                              f"{config.KAGGLE_SESSION_MAX_MIN}", "warn")
        overrides["time_budget_min"] = config.KAGGLE_SESSION_MAX_MIN
    # And never more than the account can pay for: the trainer has to be the thing that
    # ends the session, not Kaggle's quota line.
    fits = session_budget_min(job, free_hours if free_hours is not None
                              else free_gpu_hours(account))
    if fits < int(overrides["time_budget_min"]):
        db.log_job(job["id"], f"{account['label']} has {fits + config.SESSION_SETUP_MIN} min "
                              f"of quota left, so this session trains for {fits} min "
                              f"instead of {overrides['time_budget_min']} "
                              f"({config.SESSION_SETUP_MIN} min of it goes on setup)",
                   "warn", source="tick")
        overrides["time_budget_min"] = fits

    # Session 1 starts fresh only if the relay repo has nothing in it. Any later session
    # must resume, and kernel_builder makes a missing checkpoint fatal there.
    relay_files = _safe_repo_files(job["ckpt_repo"], token)
    has_ckpt = any(f["path"] == "ckpt_latest.pt" for f in relay_files)
    resume_from = "ckpt_latest.pt" if has_ckpt else ""
    if has_ckpt:
        remote = fetch_progress_json(job) or {}
        size = next((f["size"] for f in relay_files if f["path"] == "ckpt_latest.pt"), 0)
        db.log_job(job["id"], f"resuming from {job['ckpt_repo']}/ckpt_latest.pt "
                              f"({size/1e9:.2f} GB, step={remote.get('step')}, "
                              f"tokens={remote.get('tokens')})", source="tick")
    elif seq > 1:
        # kernel_builder makes this fatal inside the kernel; say so here too, because
        # this is the shape of the worst failure this project has had (a resume session
        # silently restarting at step 0 and burning 500 minutes).
        db.log_job(job["id"], f"session {seq} has no checkpoint in {job['ckpt_repo']} — "
                              "the kernel will stop rather than restart from step 0",
                   "warn", source="tick")
    else:
        db.log_job(job["id"], f"no checkpoint in {job['ckpt_repo']}: session 1 starts fresh",
                   source="tick")

    mirror_min = int(dict(job).get("mirror_every_min") or 0) or config.MIRROR_EVERY_MIN
    source = kernel_builder.build(
        script["source"],
        hf_token=token,
        data_repo=src["repo_id"],
        data_repo_type=src["repo_type"],
        bin_path=src["bin_path"],
        idx_path=src["idx_path"],
        ckpt_repo=job["ckpt_repo"],
        resume_from=resume_from,
        seq=seq,
        job_id=job["id"],
        account_label=account["label"],
        kernel_ref=ref,
        mirror_every_min=mirror_min,
        heartbeat_min=config.HEARTBEAT_MIN,
        cfg_overrides=overrides,
    )
    db.log_job(job["id"],
               f"pushing session {seq} to {ref}: kernel {len(source)/1024:.0f} KB, "
               f"cfg {json.dumps({k: overrides[k] for k in sorted(overrides)})}",
               source="kaggle")

    t0 = time.time()
    resp = client.push_kernel(owner, slug, source, gpu=True, private=True, internet=True)
    log.info("job %s: kernels/push returned in %.1fs: %s", job["id"], time.time() - t0,
             json.dumps(resp)[:400] if isinstance(resp, dict) else resp)
    # Kaggle reports an attach that did not happen in the response body rather than as an
    # error. It cannot happen for this app (the data comes from Hugging Face, no dataset
    # is attached), but if a future change attaches one, silence here would mean a session
    # running without its data.
    bad = (resp or {}).get("invalidDatasetSources") or []
    if bad:
        db.log_job(job["id"], f"Kaggle could not attach: {bad}", "warn", source="kaggle")
    # Trust the ref Kaggle reports over the one we asked for: it owns slug generation, and
    # tracking the wrong ref means every later status and log call 403s. It reports it as a
    # URL path (/code/owner/slug), so normalise before storing.
    actual = normalize_ref((resp or {}).get("ref"), fallback=ref)
    if actual != ref:
        db.log_job(job["id"], f"Kaggle named the kernel {actual} (asked for {ref})", "warn")
        ref = actual

    sid = db.ex("INSERT INTO job_sessions(job_id, account_id, kernel_ref, seq, status, "
                "started_at, last_poll) VALUES(?,?,?,?,?,?,?)",
                (job["id"], account["id"], ref, seq, "pushed", time.time(), time.time()))
    db.ex("UPDATE jobs SET total_sessions=total_sessions+1, status='running', "
          "last_error=NULL, updated_at=? WHERE id=?", (time.time(), job["id"]))
    db.log_job(job["id"], f"session {seq} pushed to {ref} on {account['label']} "
                          f"(resume={'yes' if resume_from else 'fresh start'}, "
                          f"budget {overrides['time_budget_min']} min, "
                          f"mirror every {mirror_min} min, "
                          f"heartbeat every {config.HEARTBEAT_MIN} min)", source="kaggle")
    db.log_job(job["id"], f"watch it at https://www.kaggle.com/code/{ref}", source="kaggle")
    return sid


def _safe_repo_files(repo_id, token):
    try:
        return hf_client.list_repo_files(repo_id, token=token, repo_type="model")
    except Exception as e:                                        # noqa: BLE001
        # An empty list means "no checkpoint", which decides whether the next session
        # resumes or starts over, so never swallow the reason.
        log.warning("cannot list %s: %s: %s", repo_id, type(e).__name__, e)
        return []


# --------------------------------------------------------------------------------------
# the tick
# --------------------------------------------------------------------------------------

def active_session(job_id):
    """The session still in flight, if any. Anything Kaggle calls terminal is not."""
    return db.q1(f"SELECT * FROM job_sessions WHERE job_id=? AND LOWER(status) NOT IN "
                 f"({_TERMINAL_SQL}) ORDER BY seq DESC LIMIT 1", (job_id, *TERMINAL))


def poll_session(job, session):
    """Ask Kaggle what the session is doing, and the relay what it has to say for itself.

    Two sources, because neither is enough on its own:

      Kaggle knows the session's status (queued/running/complete/error) but refuses to
      serve the log of a kernel that is still running — 403 on kernels.get. So while a
      session is in flight, Kaggle can say "running" and nothing else.

      The relay repo has whatever the kernel last pushed: progress.json (step, loss,
      tokens, phase) and session_tail.log (the kernel's own stdout). That is where a
      still-running session's progress, and any traceback, actually comes from.

    Returns True when the session has reached a terminal state.
    """
    account = db.q1("SELECT * FROM kaggle_accounts WHERE id=?", (session["account_id"],))
    if not account:
        db.ex("UPDATE job_sessions SET status='error', message=?, finished_at=? WHERE id=?",
              ("the account was removed", time.time(), session["id"]))
        db.log_job(job["id"], f"s{session['seq']}: its Kaggle account was removed",
                   "error", source="tick")
        return True
    client = account_client(account)
    owner, slug = session["kernel_ref"].split("/", 1)

    try:
        st = client.kernel_status(owner, slug)
    except KaggleError as e:
        # Do not mark the session dead on a transport error: it is very probably still
        # training, and giving up here would push a second session for the same job.
        db.log_job(job["id"], f"s{session['seq']}: kernels/status failed ({e}); "
                              "leaving the session as it is", "warn", source="kaggle")
        db.ex("UPDATE job_sessions SET last_poll=? WHERE id=?",
              (time.time(), session["id"]))
        return False
    status = (st.get("status") or "unknown").lower()
    terminal = status in TERMINAL

    prog, prog_src, text = None, None, ""
    if terminal:
        # The finished log is the better source: it carries every step, not just the last
        # one the kernel managed to mirror.
        try:
            text = client.kernel_log(owner, slug, tail=4000)
            prog = parse_progress(text)
            prog_src = "kernel log"
            final = parse_final(text)
            if final:
                # Exact totals beat the rounded ones off the last step line, and a session
                # that resumed past its budget prints no step line at all.
                prog = {**(prog or {}), **final}
                prog_src = "the kernel log's [done] line"
            _log_trouble(job, session, text, "kernel log")
        except KaggleError as e:
            db.log_job(job["id"], f"s{session['seq']}: could not read the finished log: {e}",
                       "warn", source="kaggle")

    remote = fetch_progress_json(job) or {}
    mine = remote.get("seq") == session["seq"]
    if prog is None and mine and remote.get("step") is not None:
        prog = {"step": remote["step"], "loss": remote.get("loss"),
                "kt_s": remote.get("kt_s"), "tokens": remote.get("tokens") or 0}
        prog_src = "relay progress.json"

    # Did the trainer stop because the job's token budget is spent? The kernel puts the
    # answer in progress.json; the log line it comes from is the fallback for a session
    # pushed by an older kernel.
    hit_budget = bool(mine and remote.get("budget_reached")) or bool(BUDGET_RE.search(text))

    fields = {"status": status, "last_poll": time.time()}
    if prog:
        fields.update(step=prog["step"], tokens=prog["tokens"])
        # A source that carries no loss (the [done] line) must not blank the one on record.
        if prog.get("loss") is not None:
            fields["loss"] = prog["loss"]
        if prog.get("kt_s") is not None:
            fields["kt_s"] = prog["kt_s"]
    if mine or hit_budget:
        # This row is what job_is_finished reads the verdict back out of, so the flag goes
        # in even when it was the kernel log rather than the relay that carried it. A
        # kernel from before the flag existed reports no budget either, so stamp the one
        # this session was launched with — the verdict is only honoured for that budget.
        record = dict(remote)
        if hit_budget:
            record["budget_reached"] = True
            record.setdefault("exit_tokens",
                              int(json.loads(job["cfg_overrides"] or "{}")
                                  .get("exit_tokens") or 0))
        fields["progress"] = json.dumps(record)
        if mine and remote.get("elapsed_min") is not None:
            fields["elapsed_min"] = remote["elapsed_min"]

    # The kernel's own stdout, mirrored to the relay. Kept on the session row so the UI
    # can show it, and scanned for the handful of lines that mean the run is in trouble.
    tail = fetch_session_tail(job) if mine or not terminal else None
    if tail:
        fields["log_tail"] = tail[-100_000:]
        fields["log_tail_at"] = time.time()
        if tail != (session["log_tail"] or ""):
            _log_trouble(job, session, tail, "relay session log")

    sets = ", ".join(f"{k}=?" for k in fields)
    db.ex(f"UPDATE job_sessions SET {sets} WHERE id=?", (*fields.values(), session["id"]))

    phase = remote.get("phase") if mine else None
    if prog:
        db.ex("UPDATE jobs SET last_step=?, last_tokens=?, "
              "last_loss=COALESCE(?, last_loss), updated_at=? WHERE id=?",
              (prog["step"], prog["tokens"], prog.get("loss"), time.time(), job["id"]))
        target = json.loads(job["cfg_overrides"] or "{}").get("exit_tokens") or 0
        pct = f" — {100 * prog['tokens'] / int(target):.2f}% of the budget" if target else ""
        loss_txt = f"loss {prog['loss']:.4f} " if prog.get("loss") is not None else ""
        kt_txt = f"{prog['kt_s']:.2f} kt/s " if prog.get("kt_s") is not None else ""
        db.log_job(job["id"], f"s{session['seq']} {status}"
                              f"{f' [{phase}]' if phase else ''} — step {prog['step']:,} "
                              f"{loss_txt}{kt_txt}"
                              f"{prog['tokens']/1e6:.1f}M tokens{pct} (via {prog_src})",
                   source="tick")
    else:
        db.log_job(job["id"], f"s{session['seq']} {status}"
                              f"{f' [{phase}]' if phase else ''} — no progress reported yet"
                              + (f" ({remote.get('note')})" if mine and remote.get("note") else ""),
                   source="tick")

    # A session Kaggle calls running that has stopped pushing heartbeats is the one shape
    # of failure that used to be invisible: the kernel is alive but wedged, or its network
    # is gone, and nothing else will say so.
    if not terminal and mine and remote.get("updated_at"):
        quiet_min = (time.time() - float(remote["updated_at"])) / 60
        if quiet_min > config.STALL_AFTER_MIN:
            db.log_job(job["id"], f"s{session['seq']} STALLED? no heartbeat for "
                                  f"{quiet_min:.0f} min (phase was {phase}); "
                                  f"check https://www.kaggle.com/code/{session['kernel_ref']}",
                       "warn", source="tick")
    elif not terminal and not remote:
        started_min = (time.time() - (session["started_at"] or time.time())) / 60
        if started_min > config.STALL_AFTER_MIN:
            db.log_job(job["id"], f"s{session['seq']} has pushed nothing to the relay in "
                                  f"{started_min:.0f} min — the kernel may be queued, or "
                                  f"its Hugging Face token may be wrong", "warn",
                       source="tick")

    refresh_quota(account, client)

    if terminal:
        msg = st.get("failureMessage") or ""
        db.ex("UPDATE job_sessions SET finished_at=?, message=? WHERE id=?",
              (time.time(), msg[:500], session["id"]))
        db.log_job(job["id"], f"session {session['seq']} finished: {status} {msg}".strip(),
                   "error" if status == "error" else "info", source="kaggle")
        if status == "error" and not msg:
            db.log_job(job["id"], f"s{session['seq']} failed without a message from Kaggle "
                                  "— the tail of its own log is on the session row",
                       "error", source="kaggle")
        if hit_budget:
            db.log_job(job["id"], f"s{session['seq']}: the trainer stopped because it had "
                                  "reached exit_tokens — this is the end of the run, not "
                                  "the end of a session", source="tick")
        download_checkpoint_async(job, f"(after session {session['seq']})")
        return True
    return False


def _log_trouble(job, session, text, where):
    """Copy the lines that mean trouble out of a kernel log into the job's log.

    A traceback inside a 5 MB kernel log is invisible unless someone goes looking. These
    few lines are what turns "the session failed" into "the session failed *here*".
    """
    hits = []
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        if TROUBLE_RE.search(line):
            hits.append("\n".join(lines[i:i + 6]))
            if len(hits) >= 3:
                break
    for h in hits:
        db.log_job(job["id"], f"s{session['seq']} trouble in the {where}:\n{h[:1200]}",
                   "error", source="kaggle")


def trainer_hit_budget(job_id, target):
    """Did the newest finished session end with the trainer saying the budget was spent?

    Read back off the session row, because that is where poll_session parks the kernel's
    own verdict. It is the only end-of-run signal that does not depend on a token count
    the server had to round.

    The verdict has to be about the budget the job is running to *now*: raising
    exit_tokens to carry a finished run further is a normal thing to do, and a stale
    "reached" from the smaller budget would end the job again the moment it was started.
    A kernel from before this was recorded says nothing, and is left to the token count.
    """
    r = db.q1("SELECT progress FROM job_sessions WHERE job_id=? AND finished_at IS NOT NULL "
              "ORDER BY seq DESC LIMIT 1", (job_id,))
    if not r or not r["progress"]:
        return False
    try:
        prog = json.loads(r["progress"])
    except ValueError:
        return False
    return bool(prog.get("budget_reached")) and int(prog.get("exit_tokens") or 0) == target


def idle_streak(job_id, limit=20):
    """How many sessions in a row have finished without the run getting any further.

    A session that ends at the step it started from has done nothing but spend an
    account's GPU quota and hand the same checkpoint back, and the next session, built the
    same way from the same checkpoint, will do exactly the same. Left alone that is an
    endless relay — this run pushed 37 sessions across five accounts in a day that way.
    """
    rows = db.q("SELECT step FROM job_sessions WHERE job_id=? AND finished_at IS NOT NULL "
                "ORDER BY seq DESC LIMIT ?", (job_id, limit))
    streak, best = 0, None
    for r in reversed(rows):                      # oldest first
        if r["step"] is not None and (best is None or r["step"] > best):
            best, streak = r["step"], 0
        else:
            streak += 1
    return streak


def job_is_finished(job):
    """Has the job reached the budget it was given?"""
    if job["max_sessions"] and job["total_sessions"] >= job["max_sessions"]:
        return f"reached max_sessions={job['max_sessions']}"
    target = int(json.loads(job["cfg_overrides"] or "{}").get("exit_tokens") or 0)
    if not target:
        return None
    if trainer_hit_budget(job["id"], target):
        return f"the trainer reached exit_tokens={target:,} and wrote its final weights"
    tokens = job["last_tokens"] or 0
    if tokens >= target:
        return f"reached exit_tokens={target:,}"
    # The count above usually comes off a step line, which rounds tokens down to 0.1M and
    # is printed every 20 steps. A run that stops exactly on its budget therefore reports a
    # number just under it for ever, so the last fraction of a percent has to count as
    # arrival — the alternative is a job that can never be finished.
    short = target - tokens
    if short <= target * config.EXIT_TOKENS_SLACK:
        return (f"within {short:,} tokens of exit_tokens={target:,} "
                f"({100 * short / target:.3f}% short, and the count is rounded)")
    return None


def tick_job(job, blocking=True):
    """One pass over a job. Returns False if another pass is already in progress."""
    lock = job_lock(job["id"])
    if not lock.acquire(blocking=blocking):
        return False
    try:
        _tick_job(job)
    finally:
        lock.release()
    return True


def _tick_job(job):
    session = active_session(job["id"])
    if session:
        ended = poll_session(job, dict(session))
        if not ended:
            return
        job = dict(db.q1("SELECT * FROM jobs WHERE id=?", (job["id"],)))

    # A paused job is followed to the end of its in-flight session, then left alone.
    if job["status"] != "running":
        log.info("job %s: %s, not launching anything", job["id"], job["status"])
        return

    done = job_is_finished(job)
    if done:
        db.ex("UPDATE jobs SET status='done', updated_at=? WHERE id=?", (time.time(), job["id"]))
        db.log_job(job["id"], f"job complete — {done}", source="tick")
        return

    # The backstop for every other way a run can stop making progress and still look
    # launchable. Stopping needs a person to look at the newest session and press start
    # again; the thing it replaces is quota disappearing into identical sessions unwatched.
    idle = idle_streak(job["id"])
    if idle >= config.IDLE_SESSIONS_BEFORE_STOP:
        why = (f"{idle} sessions in a row finished without the run advancing a step — "
               f"not launching another one on the same checkpoint. Read s{job['total_sessions']}'s "
               f"log, fix what it shows, then start the job again.")
        db.ex("UPDATE jobs SET status='error', last_error=?, updated_at=? WHERE id=?",
              (why, time.time(), job["id"]))
        db.log_job(job["id"], why, "error", source="tick")
        return

    account, why, free_hours = pick_account(job)
    if not account:
        db.log_job(job["id"], f"waiting: {why}", "warn", source="tick")
        db.ex("UPDATE jobs SET last_error=?, updated_at=? WHERE id=?",
              (why, time.time(), job["id"]))
        return

    try:
        launch_session(job, account, free_hours)
    except Exception as e:                                        # noqa: BLE001
        log.exception("job %s: launch on %s failed", job["id"], account["label"])
        db.ex("UPDATE jobs SET last_error=?, updated_at=? WHERE id=?",
              (str(e)[:500], time.time(), job["id"]))
        db.log_job(job["id"], f"launch on {account['label']} failed: "
                              f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}",
                   "error", source="tick")


def tick():
    """One pass over every job that is not finished. Never raises."""
    t0 = time.time()
    _TICK["last_start"] = t0
    _TICK["count"] += 1
    jobs = db.q("SELECT * FROM jobs WHERE status IN ('running','paused')")
    _TICK["jobs_seen"] = len(jobs)
    log.info("tick #%d: %d job(s) to look at", _TICK["count"], len(jobs))
    errors = []
    for job in jobs:
        try:
            if not tick_job(dict(job), blocking=False):
                log.info("job %s: a tick is already in progress, skipping", job["id"])
                continue
            db.prune_job_log(job["id"])
        except Exception as e:                                    # noqa: BLE001
            errors.append(f"job {job['id']}: {type(e).__name__}: {e}")
            log.exception("job %s: tick failed", job["id"])
            db.log_job(job["id"], f"tick failed: {type(e).__name__}: {e}\n"
                                  f"{traceback.format_exc()[-1200:]}", "error", source="tick")
    _TICK["last_end"] = time.time()
    _TICK["duration_s"] = round(_TICK["last_end"] - t0, 2)
    _TICK["last_error"] = "; ".join(errors) or None
    log.info("tick #%d done in %.1fs%s", _TICK["count"], _TICK["duration_s"],
             f" with {len(errors)} error(s)" if errors else "")


# --------------------------------------------------------------------------------------
# thread
# --------------------------------------------------------------------------------------

def _loop():
    log.info("orchestrator loop started: a pass every %d s (%.0f min)",
             config.POLL_INTERVAL_SEC, config.POLL_INTERVAL_SEC / 60)
    # A short first pass so a freshly started job does not sit idle for a full period.
    _wake.wait(3)
    while not _stop.is_set():
        try:
            tick()
        except Exception as e:                                    # noqa: BLE001
            # The loop must outlive anything one pass can throw; a dead loop means a run
            # that quietly stops chaining sessions.
            _TICK["last_error"] = f"{type(e).__name__}: {e}"
            log.exception("tick raised; the loop continues")
        _wake.clear()
        _wake.wait(config.POLL_INTERVAL_SEC)
    log.info("orchestrator loop stopped")


def start():
    global _thread
    if _thread and _thread.is_alive():
        return
    _stop.clear()
    _thread = threading.Thread(target=_loop, name="sow-orchestrator", daemon=True)
    _thread.start()


def stop():
    _stop.set()
    _wake.set()


def kick():
    """Ask the loop to run a tick now instead of at the next period."""
    _wake.set()


def status():
    """Enough to tell a healthy loop from a thread that is alive but not working."""
    alive = bool(_thread and _thread.is_alive())
    late = None
    if _TICK["last_end"]:
        late = round(time.time() - _TICK["last_end"], 1)
    return {
        "running": alive,
        "interval_sec": config.POLL_INTERVAL_SEC,
        "ticks": _TICK["count"],
        "last_tick_at": _TICK["last_end"],
        "seconds_since_last_tick": late,
        "last_tick_duration_s": _TICK["duration_s"],
        "last_tick_jobs": _TICK["jobs_seen"],
        "last_error": _TICK["last_error"],
        # A tick that has not finished in three periods is stuck on something (a 2.3 GB
        # download, a hung request); say so rather than reporting a bare "running".
        "healthy": alive and (late is None or late < config.POLL_INTERVAL_SEC * 3),
        "settings": {
            "mirror_every_min": config.MIRROR_EVERY_MIN,
            "heartbeat_min": config.HEARTBEAT_MIN,
            "stall_after_min": config.STALL_AFTER_MIN,
            "min_gpu_hours": config.MIN_GPU_HOURS_TO_START,
            "setup_min": config.SESSION_SETUP_MIN,
            "session_max_min": config.KAGGLE_SESSION_MAX_MIN,
            "exit_tokens_slack": config.EXIT_TOKENS_SLACK,
            "idle_sessions_stop": config.IDLE_SESSIONS_BEFORE_STOP,
        },
    }
