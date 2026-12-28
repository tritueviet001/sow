"""Turn an editable trainer into a self-contained Kaggle script kernel.

A Kaggle script kernel is one file run with no argv, so everything the run needs has to
be baked in: the CFG values, the Hugging Face token, which .bin/.idx to pull, and where
to put the checkpoint when the session ends.

The generated file is three parts:

  prelude   tees the session's own output to a file, installs huggingface_hub, pulls the
            data files and the resume checkpoint out of Hugging Face, and starts one
            background thread that mirrors progress (often, tiny) and the checkpoint
            (rarely, 2.3 GB) back up while training runs
  trainer   the user's script, unchanged except for the CFG block
  epilogue  a last upload after main() returns, then a history squash so the repo keeps
            only the newest checkpoint

The watchdog matters more than it looks. Kaggle kills a session at the wall-clock limit
with no notice and the epilogue never runs; without a mid-run mirror the whole session's
progress is lost. It also means a session that dies is still resumable from wherever the
last mirror got to.

The heartbeat matters just as much for a different reason: **Kaggle refuses to serve the
log of a kernel that is still running** (403 on kernels.get). For eight hours a session
is a black box — a crashed run, a run stuck installing torch and a run training happily
all look identical from the outside. So the kernel keeps a copy of its own stdout and
pushes the tail of it, plus the trainer's csv, to the relay repo every couple of minutes.
That file is what the server shows as the live log.
"""
import json
import re

MARKER = "/kaggle/working/.sow_prelude_done"

PRELUDE = '''\
########################################################################################
# sow-v1.1 prelude — generated, do not edit inside Kaggle (edit the script in the web UI)
########################################################################################
import os as _os, sys as _sys, json as _json, time as _time, threading as _threading
import subprocess as _subprocess, shutil as _shutil, glob as _glob, re as _re
import traceback as _traceback, atexit as _atexit

SOW = _json.loads(r"""__SOW_CONFIG__""")

_OUT = "/kaggle/working/out"
_DATA = "/kaggle/working/sow_data"
_MARKER = "__MARKER__"
_os.makedirs(_OUT, exist_ok=True)
_os.makedirs(_DATA, exist_ok=True)

_SESSION_LOG = _os.path.join(_OUT, "session.log")
_CKPT = _os.path.join(_OUT, "ckpt_latest.pt")
_LOG = _os.path.join(_OUT, "train_log.csv")
_REEXEC = _os.path.exists(_MARKER)


class _Tee:
    """Everything printed also lands in a file, so the kernel can ship its own log.

    Kaggle hides a running kernel's log, and the log is the only thing that says whether
    a session is training, stuck in pip, or already dead. Writes to the file are
    best-effort: a full disk must not take the training run down with it.
    """

    def __init__(self, stream, path):
        self._s = stream
        try:
            self._f = open(path, "a", buffering=1, errors="replace")
        except OSError:
            self._f = None

    def write(self, s):
        n = self._s.write(s)
        if self._f is not None:
            try:
                self._f.write(s)
            except (OSError, ValueError):
                pass
        return n

    def flush(self):
        try:
            self._s.flush()
        except (OSError, ValueError):
            pass
        if self._f is not None:
            try:
                self._f.flush()
            except (OSError, ValueError):
                pass

    def isatty(self):
        return False

    def fileno(self):
        return self._s.fileno()


_sys.stdout = _Tee(_sys.stdout, _SESSION_LOG)
_sys.stderr = _Tee(_sys.stderr, _SESSION_LOG)


def _say(*a):
    print("[sow]", *a, flush=True)


def _pip(*pkgs):
    _subprocess.call([_sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs])


_STATE = {
    "phase": "prelude" if not _REEXEC else "prelude(re-exec)",
    "note": "",
    "started_at": _time.time(),
    "last_ckpt_push": 0.0,
    "ckpt_pushes": 0,
    "heartbeats": 0,
    "errors": [],
    # Filled in by the epilogue from the trainer's own last words. The server needs to
    # know *why* the trainer stopped: a session that ran out of time is followed by
    # another one, a run that spent its token budget is the end of the job.
    "budget_reached": False,
    "final": {},
}

_say("=" * 78)
# The account label and the kernel's owner stay out of stdout for the same reason they
# stay out of progress.json: the tail of this log is pushed to the public relay repo as
# session_tail.log, and the owner half of a kernel ref *is* the Kaggle username. The slug
# still says which job and which trainer this notebook is.
_say(f"job {SOW['job_id']} session seq={SOW['seq']}")
_say(f"kernel   {SOW['kernel_ref'].split('/')[-1]}")
_say(f"data     {SOW['data_repo_type']}:{SOW['data_repo']}/{SOW['bin_path']}")
_say(f"relay    model:{SOW['ckpt_repo']}")
_say(f"resume   {SOW['resume_from'] or '(fresh start)'}")
_say(f"mirror   checkpoint every {SOW['mirror_every_min']} min, "
     f"heartbeat every {SOW['heartbeat_min']} min")
_say(f"re-exec  {_REEXEC} (True = torch was reinstalled and we are on the second pass)")
_say("=" * 78)

# The trainer may re-exec itself to install a Pascal-capable torch. Everything below is
# idempotent, but the pip install and the hub imports cost a minute, so skip that part on
# the second pass.
if not _REEXEC:
    _say("installing huggingface_hub + hf_transfer")
    _pip("huggingface_hub", "hf_transfer")

# Both, because the hub renamed the knob: recent versions ignore HF_HUB_ENABLE_HF_TRANSFER
# and warn about it, older ones do not know HF_XET_HIGH_PERFORMANCE. Setting both keeps the
# fast path on either, and keeps a deprecation warning out of the session log — a log this
# noisy is one nobody reads.
_os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
_os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
# Every 2.3 GB mirror wrote a few thousand progress-bar lines into this session's log, and
# they are what the relay tail and the finished Kaggle log end up holding — the trainer's
# own last words get pushed out by a picture of an upload. The mirror already reports its
# size and rate in one line.
_os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from huggingface_hub import HfApi, hf_hub_download   # noqa: E402
from huggingface_hub import CommitOperationAdd       # noqa: E402

_HF = HfApi(token=SOW["hf_token"])


def _fetch(repo, path, repo_type, dest_dir, tries=4):
    """Download one file out of a hub repo, retrying, reporting size and rate.

    A single dropped connection two hours into a session used to cost the whole session,
    so a transient failure is retried; a permanent one (missing file, bad token) still
    raises on the last attempt.
    """
    dest = _os.path.join(dest_dir, _os.path.basename(path))
    if _os.path.exists(dest) and _os.path.getsize(dest) > 0:
        _say(f"have {dest} ({_os.path.getsize(dest)/1e6:.0f} MB)")
        return dest
    last = None
    for attempt in range(1, tries + 1):
        try:
            _say(f"downloading {repo_type}:{repo}/{path} (attempt {attempt}/{tries}) ...")
            t0 = _time.time()
            src = hf_hub_download(repo, path, repo_type=repo_type, token=SOW["hf_token"],
                                  local_dir=dest_dir + "/_hf")
            _os.replace(src, dest)
            dt = _time.time() - t0
            size = _os.path.getsize(dest)
            _say(f"got {dest} ({size/1e6:.0f} MB in {dt:.0f}s, {size/max(1e-9, dt)/1e6:.0f} MB/s)")
            return dest
        except Exception as e:                                   # noqa: BLE001
            last = e
            _say(f"download failed: {type(e).__name__}: {e}")
            if attempt < tries:
                _time.sleep(20 * attempt)
    raise last


def _progress():
    """Last row of the trainer's csv: step,loss,lr,kt_s,tokens,vram,elapsed_min."""
    try:
        with open(_LOG) as f:
            rows = [ln for ln in f.read().splitlines() if ln.strip()]
        step, loss, lr, kts, toks, vram, mins = rows[-1].split(",")
        return {"step": int(step), "loss": float(loss), "kt_s": float(kts),
                "tokens": int(toks), "vram_gb": float(vram), "elapsed_min": float(mins)}
    except Exception:                                        # noqa: BLE001
        return {}


# The trainer's last two lines: why it stopped, and the exact totals it stopped on.
_EXIT_RE = _re.compile(r"^\\[exit\\] reached exit_tokens=", _re.M)
_DONE_RE = _re.compile(r"^\\[done\\] steps=(\\d+) tokens=([\\d,]+)", _re.M)


def _verdict():
    """Why the trainer stopped, read back out of its own output.

    Without this the server has to infer the end of a run from the step lines, which round
    the token count down to 0.1M and are printed every 20 steps — so a run that stops
    exactly on its token budget reports a number just under it, and the server, seeing a
    budget not yet reached, pushes another session. A session that resumes from a
    checkpoint already at the budget is worse: the trainer exits before step 1, prints no
    step line at all, and the relay went out with step=None. That is an endless relay of
    ten-minute sessions, one per account, until the weekly quota is gone.
    """
    text = _tail(_SESSION_LOG, lines=3000, cap=2_000_000)
    out = {"budget_reached": bool(_EXIT_RE.search(text)), "final": {}}
    m = None
    for m in _DONE_RE.finditer(text):
        pass
    if m:
        out["final"] = {"step": int(m.group(1)), "tokens": int(m.group(2).replace(",", ""))}
    return out


def _tail(path, lines=400, cap=96_000):
    try:
        size = _os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - cap))
            text = f.read().decode("utf-8", "replace")
        if size > cap:
            text = "... (earlier output trimmed)\\n" + text.split("\\n", 1)[-1]
        return "\\n".join(text.splitlines()[-lines:])
    except OSError:
        return ""


def _meta(reason):
    # The csv is this session's own, so it is empty when the trainer exited before its
    # first step — exactly the case the totals from the [done] line have to cover, or the
    # server sees a finished run report step=None and starts another session.
    prog = _progress() or dict(_STATE["final"])
    # No account label and no kernel ref in here. progress.json is pushed to the relay
    # repo, which is public, and those two name the Kaggle account this session is
    # running on. The server does not need them from the kernel: job_log already has
    # "session N pushed to <owner/slug> on <label>", and job_sessions.kernel_ref is what
    # the UI links to.
    return {"job_id": SOW["job_id"], "seq": SOW["seq"],
            "budget_reached": _STATE["budget_reached"],
            "exit_tokens": SOW.get("exit_tokens") or 0,
            "reason": reason, "phase": _STATE["phase"],
            "note": _STATE["note"], "session_min": (_time.time() - _STATE["started_at"]) / 60,
            "ckpt_pushes": _STATE["ckpt_pushes"], "heartbeats": _STATE["heartbeats"],
            "errors": _STATE["errors"][-5:], "updated_at": _time.time(),
            "ckpt_size_bytes": _os.path.getsize(_CKPT) if _os.path.exists(_CKPT) else 0,
            "ckpt_mtime": _os.path.getmtime(_CKPT) if _os.path.exists(_CKPT) else 0,
            **prog}


_hb_lock = _threading.Lock()


def _heartbeat(reason="tick"):
    """Push progress.json + the tail of this session's own log + the loss csv.

    Small (tens of KB) and frequent: it is the only window into a running session,
    because Kaggle answers a log request for a running kernel with 403. One commit for
    all three files, so the relay's history stays short enough to squash cheaply.
    """
    with _hb_lock:
        meta = _meta(reason)
        ops = [
            CommitOperationAdd("progress.json",
                               _json.dumps(meta, indent=1, default=str).encode()),
            CommitOperationAdd("session_tail.log", _tail(_SESSION_LOG).encode()),
        ]
        if _os.path.exists(_LOG) and _os.path.getsize(_LOG) < 4_000_000:
            ops.append(CommitOperationAdd("train_log.csv", _LOG))
        _HF.create_commit(repo_id=SOW["ckpt_repo"], repo_type="model", operations=ops,
                          commit_message=f"heartbeat {_STATE['phase']} "
                                         f"step={meta.get('step')} ({reason})")
        _STATE["heartbeats"] += 1
        return meta


def _phase(phase, note=""):
    """Record what the session is doing now and tell the server straight away.

    Setup takes ten minutes or more (pip, 4 GB of data, a torch reinstall, a CUDA
    compile). Without this the first twenty minutes of every session look exactly like a
    hang.
    """
    _STATE["phase"] = phase
    _STATE["note"] = note
    _say(f"phase: {phase}" + (f" — {note}" if note else ""))
    try:
        _heartbeat("phase")
    except Exception as e:                                   # noqa: BLE001
        _say(f"heartbeat failed (non-fatal): {type(e).__name__}: {e}")


def _push_ckpt(reason):
    """Mirror out/ckpt_latest.pt to the relay repo. Returns True if anything was sent.

    No staging copy is needed for correctness: a hub upload lands as one commit, so
    ckpt_latest.pt either stays at its previous revision or jumps whole to the new one. A
    push killed halfway leaves the old checkpoint intact and resumable.
    """
    with _hb_lock:
        if not _os.path.exists(_CKPT):
            return False
        mtime = _os.path.getmtime(_CKPT)
        if mtime <= _STATE["last_ckpt_push"]:
            return False
        size = _os.path.getsize(_CKPT)
        prog = _progress()
        _say(f"mirror ({reason}) step={prog.get('step')} {size/1e9:.2f} GB -> "
             f"{SOW['ckpt_repo']}/ckpt_latest.pt")
        t0 = _time.time()
        # Copy first: the trainer rewrites ckpt_latest.pt on its own schedule and an
        # upload reading the file while save_ckpt replaces it would ship a torn blob.
        _snap = _CKPT + ".mirror"
        _shutil.copyfile(_CKPT, _snap)
        try:
            _HF.upload_file(
                path_or_fileobj=_snap, path_in_repo="ckpt_latest.pt",
                repo_id=SOW["ckpt_repo"], repo_type="model",
                commit_message=f"step={prog.get('step')} tokens={prog.get('tokens')} ({reason})")
        finally:
            _os.path.exists(_snap) and _os.remove(_snap)
        dt = _time.time() - t0
        _STATE["last_ckpt_push"] = mtime
        _STATE["ckpt_pushes"] += 1
        _say(f"mirror done in {dt:.0f}s ({size/max(1e-9, dt)/1e6:.0f} MB/s)")
        # Squash now, not only at the end: sixteen 2.3 GB revisions in one session would
        # be 37 GB of hub storage for one useful file, and the session may never reach
        # its epilogue to clean up.
        try:
            _HF.super_squash_history(repo_id=SOW["ckpt_repo"], repo_type="model",
                                     commit_message="keep only the latest checkpoint")
            _say("squashed relay history")
        except Exception as e:                               # noqa: BLE001
            _say(f"history squash skipped: {type(e).__name__}: {e}")
        return True


def _watchdog():
    every = max(30, int(SOW["heartbeat_min"]) * 60)
    mirror_every = max(300, int(SOW["mirror_every_min"]) * 60)
    last_mirror = _time.time()
    while True:
        _time.sleep(every)
        try:
            m = _heartbeat("watchdog")
            if m.get("step"):
                _say(f"heartbeat step={m['step']} loss={m.get('loss')} "
                     f"{m.get('kt_s')} kt/s {(m.get('tokens') or 0)/1e6:.1f}M tokens")
        except Exception as e:                               # noqa: BLE001
            _STATE["errors"].append(f"heartbeat: {type(e).__name__}: {e}")
            _say(f"heartbeat error: {type(e).__name__}: {e}")
        if _time.time() - last_mirror >= mirror_every:
            last_mirror = _time.time()
            try:
                _push_ckpt("watchdog")
            except Exception as e:                           # noqa: BLE001
                _STATE["errors"].append(f"mirror: {type(e).__name__}: {e}")
                _say(f"watchdog mirror error: {type(e).__name__}: {e}")
                _say(_traceback.format_exc())


def _final_report(phase, note=""):
    """Last word from this session, whatever killed it.

    Covers three exits the epilogue cannot: a fail-fast sys.exit, an uncaught exception,
    and Kaggle's own wall-clock kill (which lands as SIGKILL and reaches nothing — that
    case is covered by the heartbeat instead).
    """
    _STATE["phase"] = phase
    _STATE["note"] = note[:2000]
    try:
        _heartbeat("final")
        _say(f"final report sent: {phase} {note[:200]}")
    except Exception as e:                                   # noqa: BLE001
        _say(f"final report failed: {type(e).__name__}: {e}")


def _excepthook(kind, value, tb):
    text = "".join(_traceback.format_exception(kind, value, tb))
    _say("SESSION CRASHED\\n" + text)
    _final_report("crashed", f"{kind.__name__}: {value}")
    _sys.__excepthook__(kind, value, tb)


_sys.excepthook = _excepthook


@_atexit.register
def _on_exit():
    # sys.exit (the trainer's fail-fast paths) does not reach the excepthook, and a
    # completed run has already reported; anything else is an exit worth explaining.
    if _STATE["phase"] not in ("complete", "crashed"):
        _final_report("exited", f"interpreter exit during {_STATE['phase']}")


# ---- training data -------------------------------------------------------------------
_phase("fetching data", f"{SOW['bin_path']} from {SOW['data_repo']}")
_bin = _fetch(SOW["data_repo"], SOW["bin_path"], SOW["data_repo_type"], _DATA)
if SOW.get("idx_path"):
    # The trainer reads the .bin as a flat uint16 memmap and does not open the .idx, but
    # it is pulled anyway so the run is reproducible from the kernel alone and so any
    # edited script that does want document boundaries finds it next to the .bin.
    _fetch(SOW["data_repo"], SOW["idx_path"], SOW["data_repo_type"], _DATA)

# ---- resume checkpoint ---------------------------------------------------------------
_resume = "none"
if SOW.get("resume_from"):
    _phase("fetching checkpoint", f"{SOW['ckpt_repo']}/{SOW['resume_from']}")
    try:
        _resume = _fetch(SOW["ckpt_repo"], SOW["resume_from"], "model", _OUT)
        # Do not let the very first mirror re-upload the checkpoint we just downloaded.
        _STATE["last_ckpt_push"] = _os.path.getmtime(_resume)
    except Exception as e:                                   # noqa: BLE001
        # A missing checkpoint on session 1 is normal. On a later session it is not, and
        # silently restarting at step 0 would burn the whole session, so stop instead.
        if SOW["seq"] > 1:
            _final_report("failed", f"cannot fetch resume checkpoint: {e}")
            raise SystemExit(f"[sow] FATAL: session {SOW['seq']} cannot fetch "
                             f"{SOW['ckpt_repo']}/{SOW['resume_from']}: {e}")
        _say(f"no resume checkpoint yet ({e}); starting fresh")
        _resume = "none"

_threading.Thread(target=_watchdog, name="sow-watchdog", daemon=True).start()
_say(f"watchdog up: heartbeat every {SOW['heartbeat_min']} min, "
     f"checkpoint every {SOW['mirror_every_min']} min")

open(_MARKER, "w").write("1")
_say(f"prelude ready: data={_bin} resume={_resume} out={_OUT}")
_phase("trainer", "prelude done, handing over to the training script")

########################################################################################
# end prelude — the trainer follows
########################################################################################
'''

EPILOGUE = '''

########################################################################################
# sow-v1.1 epilogue — runs after the trainer's main() returns
########################################################################################
_STATE["phase"] = "epilogue"
# Read the trainer's verdict now, while its last lines are still the last lines of the
# log: the uploads below add thousands of progress-bar lines on top of them.
_STATE.update(_verdict())
if _STATE["budget_reached"]:
    _say(f"trainer reached the job's token budget at {_STATE['final'] or 'unknown step'} "
         "— this is the last session of the run")
try:
    _push_ckpt("final")
    _final = _glob.glob(_os.path.join(_OUT, "*-final.pth"))
    if _final:
        _f = _final[0]
        _say(f"uploading {_os.path.basename(_f)} ({_os.path.getsize(_f)/1e9:.2f} GB)")
        _HF.upload_file(path_or_fileobj=_f, path_in_repo=_os.path.basename(_f),
                        repo_id=SOW["ckpt_repo"], repo_type="model",
                        commit_message="final weights")
    # Keep only the newest checkpoint: drop ckpt_prev.pt from the repo, then squash the
    # history so the superseded blobs stop counting against the repo's storage.
    for _stale in ("ckpt_prev.pt",):
        try:
            _HF.delete_file(_stale, repo_id=SOW["ckpt_repo"], repo_type="model",
                            commit_message="drop superseded checkpoint")
        except Exception:                                    # noqa: BLE001
            pass
    try:
        _HF.super_squash_history(repo_id=SOW["ckpt_repo"], repo_type="model",
                                 commit_message="keep only the latest checkpoint")
        _say("squashed checkpoint history")
    except Exception as _e:                                  # noqa: BLE001
        _say(f"history squash skipped: {_e}")
except Exception as _e:                                      # noqa: BLE001
    _say(f"epilogue FAILED: {_e}")
    _say(_traceback.format_exc())
    _final_report("crashed", f"epilogue: {_e}")
    raise
_p = _progress() or dict(_STATE["final"])
_final_report("complete", f"step={_p.get('step')} tokens={_p.get('tokens')}"
                          + (" (token budget reached)" if _STATE["budget_reached"] else ""))
_say("SESSION COMPLETE")
'''


def rewrite_cfg(source: str, overrides: dict) -> str:
    """Replace values inside the trainer's `CFG = dict(...)` block.

    Kaggle script kernels get no argv, so per-run config has to be edited into the file.
    Only keys the block already declares are accepted — a typo would otherwise be
    silently dropped and the run would use a default nobody asked for.
    """
    pending = dict(overrides)

    out, in_cfg, seen = [], False, set()
    for line in source.split("\n"):
        if re.match(r"^CFG\s*=\s*dict\(", line):
            in_cfg = True
        if in_cfg:
            m = re.match(r"^    (\w+)=", line)
            if m:
                seen.add(m.group(1))
                key = m.group(1)
                if key in pending:
                    line = f"    {key}={_pyliteral(pending.pop(key))},"
            if line.startswith(")"):
                in_cfg = False
        out.append(line)

    if not seen:
        raise ValueError("no `CFG = dict(...)` block found — the trainer must keep one, "
                         "with one `key=value,` per line")
    if pending:
        raise ValueError(f"CFG has no such key(s): {sorted(pending)} (known: {sorted(seen)})")
    return "\n".join(out)


def _pyliteral(v):
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float)):
        return repr(v)
    return repr(str(v))


def build(trainer_source: str, *, hf_token, data_repo, data_repo_type, bin_path, idx_path,
          ckpt_repo, resume_from, seq, job_id, account_label, kernel_ref,
          mirror_every_min, heartbeat_min=5, cfg_overrides=None):
    """Return the full kernel source for one training session."""
    sow = {
        "hf_token": hf_token,
        "data_repo": data_repo,
        "data_repo_type": data_repo_type or "dataset",
        "bin_path": bin_path,
        "idx_path": idx_path or "",
        "ckpt_repo": ckpt_repo,
        "resume_from": resume_from or "",
        "seq": seq,
        "job_id": job_id,
        # Both are for whoever opens the notebook on Kaggle, where the source is private.
        # The kernel prints neither the label nor the owner half of the ref, and puts
        # neither in progress.json — those go to the public relay repo.
        "account_label": account_label,
        "kernel_ref": kernel_ref,
        "mirror_every_min": int(mirror_every_min),
        "heartbeat_min": int(heartbeat_min),
        # Echoed back in progress.json so the server can tell a "budget reached" from this
        # session apart from one left over from a smaller budget it has since raised.
        "exit_tokens": int((cfg_overrides or {}).get("exit_tokens") or 0),
    }
    blob = json.dumps(sow)
    if '"""' in blob:
        raise ValueError("a config value contains a triple quote; refusing to build")

    overrides = dict(cfg_overrides or {})
    # These four are owned by the orchestrator: they wire the trainer to the files the
    # prelude just put on disk, and letting the UI set them would break the relay.
    overrides["out_dir"] = "/kaggle/working/out"
    overrides["data_file"] = "/kaggle/working/sow_data/*.bin"
    overrides["resume"] = f"/kaggle/working/out/{_basename(resume_from)}" if resume_from else "none"

    prelude = PRELUDE.replace("__SOW_CONFIG__", blob).replace("__MARKER__", MARKER)
    return prelude + "\n" + rewrite_cfg(trainer_source, overrides) + EPILOGUE


def _basename(p):
    return p.rsplit("/", 1)[-1] if p else ""
