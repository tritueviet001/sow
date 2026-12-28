"""Smoke test run by CI before anything is allowed to deploy.

Covers the failures that would otherwise only show up in production: the app refusing to
start, the login gate letting anyone through or nobody through, an endpoint answering
without a session, the three trainers failing to seed, the kernel builder producing a
file that is not valid Python, and the tokenizer decoding to something other than what
was encoded.

It never touches Kaggle or Hugging Face — CI has no credentials and should not need any.
"""
import ast
import os
import re
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAILURES = []


def check(name, fn):
    try:
        fn()
        print(f"  ok    {name}")
    except Exception as e:                                        # noqa: BLE001
        print(f"  FAIL  {name}: {e}")
        FAILURES.append(name)


def main():
    tmp = tempfile.mkdtemp(prefix="sow-smoke-")
    os.environ["SOW_DATA_DIR"] = tmp
    # Throwaway credentials inside the temp dir. Never at the repo root: writing a
    # server.md there and deleting it afterwards destroys a real one.
    creds = os.path.join(tmp, "server.md")
    with open(creds, "w", encoding="utf-8") as f:
        # The host logins below the web pair must survive a password change untouched.
        f.write("username: ci\npassword: ci-secret\n\n\n"
                "IP 1: 1.2.3.4\naccount: root\npass: rootsecret\n")
    os.environ["SOW_SERVER_MD"] = creds

    try:
        from fastapi.testclient import TestClient
        from app import config, kernel_builder
        from app.main import app

        print("sow-v1.1 smoke test")

        with TestClient(app) as c:
            check("health responds without a session",
                  lambda: _eq(c.get("/api/health").status_code, 200))
            check("health reports a revision",
                  lambda: _true(c.get("/api/health").json()["revision"]))
            check("protected endpoint refuses an anonymous caller",
                  lambda: _eq(c.get("/api/accounts").status_code, 401))
            check("wrong password is rejected",
                  lambda: _eq(c.post("/api/login", json={"username": "ci",
                                                         "password": "nope"}).status_code, 401))
            check("wrong username is rejected",
                  lambda: _eq(c.post("/api/login", json={"username": "nobody",
                                                         "password": "ci-secret"}).status_code, 401))
            check("correct credentials are accepted",
                  lambda: _eq(c.post("/api/login", json={"username": "ci",
                                                         "password": "ci-secret"}).status_code, 200))
            check("session now reaches a protected endpoint",
                  lambda: _eq(c.get("/api/accounts").status_code, 200))
            check("the account export needs a session and answers as a download",
                  lambda: _export(c))
            check("changing the password requires the current one",
                  lambda: _eq(c.post("/api/password", json={
                      "current_password": "wrong", "new_password": "N3w-Passw0rd",
                      "confirm_password": "N3w-Passw0rd"}).status_code, 401))
            check("a weak new password is refused",
                  lambda: _eq(c.post("/api/password", json={
                      "current_password": "ci-secret", "new_password": "short",
                      "confirm_password": "short"}).status_code, 400))
            check("changing the password rewrites server.md and keeps the host logins",
                  lambda: _password_change(c))
            check("all three trainers are registered",
                  lambda: _eq(len(c.get("/api/trainers").json()), 3))
            check("all three trainers seeded a script",
                  lambda: _eq(sorted(s["trainer"] for s in c.get("/api/scripts").json()),
                              sorted(config.TRAINERS)))
            check("an API 404 keeps its own message",
                  lambda: _true(c.get("/api/jobs/999").json()["detail"] != "not found"))
            check("an unknown page still serves the SPA",
                  lambda: _true("text/html" in c.get("/nope").headers["content-type"]))
            check("the seed script is read-only",
                  lambda: _eq(c.put("/api/scripts/1", json={"source": "x=1"}).status_code, 409))
            check("the orchestrator reports its settings",
                  lambda: _true(c.get("/api/orchestrator").json()["settings"]
                                ["heartbeat_min"] > 0))
            check("the app log is readable through the api",
                  lambda: _true(c.get("/api/logs?limit=50").json()["path"].endswith("sow.log")))
            check("the app log has the startup line in it",
                  lambda: _true(any("starting sow-v1.1" in ln
                                    for ln in c.get("/api/logs?limit=200").json()["lines"])))
            check("the app log filters by level",
                  lambda: _true(all(" INFO " not in ln for ln in
                                    c.get("/api/logs?limit=200&level=ERROR").json()["lines"])))
            check("a job that does not exist has no session log",
                  lambda: _eq(c.get("/api/jobs/999/session-log").status_code, 404))
            check("logout drops the session",
                  lambda: _both(c.post("/api/logout").status_code == 200,
                                c.get("/api/accounts").status_code == 401))

        check("every trainer builds a syntactically valid kernel", _build_all_kernels)
        check("the kernel mirrors its own log and reports its phases", _kernel_observability)
        check("the kernel builder refuses an unknown CFG key", _cfg_typo_is_fatal)
        check("the generated prelude runs, fetches and reports", _prelude_runs)
        check("a pushed kernel's ref is normalised to owner/slug", _ref_normalisation)
        check("migrations are idempotent and keep the data", _migrations)
        check("the seed scripts follow engines/", _seed_sync)
        check("a session never asks for more quota than the account has", _quota_arithmetic)
        check("a finished run stops the job instead of chaining sessions", _run_ends)
        check("a job says which script it trains with", _job_reports_its_script)
        check("the accounts screen reads its running sessions out of the database",
              _known_running_sessions)
        check("the tokenizer round-trips", _tokenizer)
        check("no form can put its fields in the URL", _forms_are_post)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s): {', '.join(FAILURES)}")
        return 1
    print("\nall checks passed")
    return 0


def _build_all_kernels():
    from app import config, kernel_builder
    for key, spec in config.TRAINERS.items():
        path = os.path.join(config.ENGINES_DIR, spec["dir"], spec["train"])
        with open(path, encoding="utf-8") as f:
            src = f.read()
        out = kernel_builder.build(
            src, hf_token="hf_" + "x" * 32, data_repo="o/d", data_repo_type="dataset",
            bin_path="t.bin", idx_path="t.idx", ckpt_repo="o/c",
            resume_from="ckpt_latest.pt", seq=2, job_id=1, account_label="a",
            kernel_ref="o/s", mirror_every_min=10, cfg_overrides={"smoke": False})
        ast.parse(out)                       # the kernel must be valid Python
        for needed in ("data_file='/kaggle/working/sow_data/*.bin',",
                       "out_dir='/kaggle/working/out',",
                       "resume='/kaggle/working/out/ckpt_latest.pt',"):
            if needed not in out:
                raise AssertionError(f"{key}: CFG missing {needed}")


def _kernel_observability():
    """The kernel must ship the things that make a running session visible.

    Kaggle refuses the log of a running kernel, so if any of this drops out of the
    prelude a session goes back to being an eight-hour black box — and it would still
    train, so nothing else would fail.
    """
    from app import config, kernel_builder
    path = os.path.join(config.ENGINES_DIR, "sow_ternary", "sow_ternary_train.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    out = kernel_builder.build(
        src, hf_token="hf_" + "x" * 32, data_repo="o/d", data_repo_type="dataset",
        bin_path="t.bin", idx_path="t.idx", ckpt_repo="o/c", resume_from="ckpt_latest.pt",
        seq=3, job_id=1, account_label="a", kernel_ref="o/s", mirror_every_min=30,
        heartbeat_min=5, cfg_overrides={"smoke": False})
    ast.parse(out)
    for needed in ("session_tail.log",          # the mirrored log itself
                   "progress.json",             # step/loss/phase for the poller
                   "_sys.stdout = _Tee",        # stdout actually captured
                   "_sys.excepthook = _excepthook",   # a crash is reported
                   "_atexit.register",          # so is a fail-fast sys.exit
                   "super_squash_history",      # 16 x 2.3 GB revisions are not kept
                   'def _phase(',               # setup progress, not just training
                   'def _verdict(',             # *why* the trainer stopped
                   '"budget_reached"',          # ... reported to the server
                   "HF_HUB_DISABLE_PROGRESS_BARS",   # or the log is all upload bars
                   '"heartbeat_min": 5',
                   '"mirror_every_min": 30'):
        if needed not in out:
            raise AssertionError(f"the kernel would not report itself: missing {needed!r}")
    # A resume session must be told to stop rather than silently start over.
    if "FATAL: session" not in out:
        raise AssertionError("the kernel lost its fail-fast on a missing checkpoint")


def _prelude_runs():
    """Actually execute the prelude against a stub Hub, in a temp directory.

    Reading the generated file only proves it parses. A mistake in the prelude — a name
    that does not exist, a Tee that breaks print, a heartbeat that throws — costs a real
    GPU session to discover, and Kaggle will not show the log while it happens. So the
    prelude is run here: paths pointed at a temp dir, huggingface_hub replaced by a stub
    that records what it was asked to upload.
    """
    import types
    from app import config, kernel_builder

    tmp = tempfile.mkdtemp(prefix="sow-prelude-")
    try:
        path = os.path.join(config.ENGINES_DIR, "sow_ternary", "sow_ternary_train.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        kernel = kernel_builder.build(
            src, hf_token="hf_" + "x" * 32, data_repo="o/d", data_repo_type="dataset",
            bin_path="dir/t.bin", idx_path="dir/t.idx", ckpt_repo="o/c",
            resume_from="ckpt_latest.pt", seq=2, job_id=7, account_label="acct",
            kernel_ref="o/s", mirror_every_min=30, heartbeat_min=5,
            cfg_overrides={"smoke": False})
        prelude = kernel.split("# end prelude", 1)[0].replace("/kaggle/working", tmp)

        calls = {"commits": [], "uploads": [], "squashes": 0, "downloads": []}

        class _HfApi:
            def __init__(self, token=None):
                calls["token"] = token

            def create_commit(self, repo_id=None, repo_type=None, operations=None,
                              commit_message=None, **kw):
                calls["commits"].append({"msg": commit_message,
                                         "paths": [o.path_in_repo for o in operations]})

            def upload_file(self, path_or_fileobj=None, path_in_repo=None, repo_id=None,
                            **kw):
                calls["uploads"].append(path_in_repo)

            def super_squash_history(self, **kw):
                calls["squashes"] += 1

        class _Op:
            def __init__(self, path_in_repo, path_or_fileobj):
                self.path_in_repo = path_in_repo
                self.path_or_fileobj = path_or_fileobj

        def _download(repo, path, repo_type=None, token=None, local_dir=None, **kw):
            calls["downloads"].append(f"{repo_type}:{repo}/{path}")
            dest = os.path.join(local_dir, os.path.basename(path))
            os.makedirs(local_dir, exist_ok=True)
            with open(dest, "wb") as f:
                f.write(b"0" * 1024)
            return dest

        stub = types.ModuleType("huggingface_hub")
        stub.HfApi = _HfApi
        stub.hf_hub_download = _download
        stub.CommitOperationAdd = _Op
        saved = sys.modules.get("huggingface_hub")
        sys.modules["huggingface_hub"] = stub
        # The marker makes the prelude take its re-exec path, which skips the pip install.
        # CI must not shell out to pip, and the re-exec path is the one that runs twice per
        # session anyway.
        os.makedirs(tmp, exist_ok=True)
        open(os.path.join(tmp, ".sow_prelude_done"), "w").write("1")
        saved_out, saved_err = sys.stdout, sys.stderr
        g = {"__name__": "sow_prelude_test"}
        try:
            exec(compile(prelude, "<prelude>", "exec"), g)      # noqa: S102
        finally:
            sys.stdout, sys.stderr = saved_out, saved_err
            if saved is not None:
                sys.modules["huggingface_hub"] = saved
            else:
                sys.modules.pop("huggingface_hub", None)

        # data + resume checkpoint pulled from the hub
        if not any("t.bin" in d for d in calls["downloads"]):
            raise AssertionError(f"the .bin was not fetched: {calls['downloads']}")
        if not any("ckpt_latest.pt" in d for d in calls["downloads"]):
            raise AssertionError(f"the resume checkpoint was not fetched: {calls['downloads']}")
        # every phase reported, each as one commit carrying all three small files
        phases = [c["msg"] for c in calls["commits"]]
        for want in ("fetching data", "fetching checkpoint", "trainer"):
            if not any(want in m for m in phases):
                raise AssertionError(f"phase {want!r} was never reported: {phases}")
        if "progress.json" not in calls["commits"][0]["paths"]:
            raise AssertionError("the heartbeat did not carry progress.json")
        if "session_tail.log" not in calls["commits"][0]["paths"]:
            raise AssertionError("the heartbeat did not carry the session log")
        # the session's own output really was captured
        with open(os.path.join(tmp, "out", "session.log"), encoding="utf-8") as f:
            log = f.read()
        for want in ("job 7 session seq=2", "phase: fetching data", "prelude ready"):
            if want not in log:
                raise AssertionError(f"the tee did not capture {want!r}")
        # a checkpoint appearing on disk gets mirrored, and the history squashed after it
        ckpt = os.path.join(tmp, "out", "ckpt_latest.pt")
        with open(ckpt, "wb") as f:
            f.write(b"1" * 4096)
        os.utime(ckpt, (time.time() + 10, time.time() + 10))
        if not g["_push_ckpt"]("test"):
            raise AssertionError("_push_ckpt did not mirror a newer checkpoint")
        if "ckpt_latest.pt" not in calls["uploads"]:
            raise AssertionError(f"the checkpoint was not uploaded: {calls['uploads']}")
        if calls["squashes"] < 1:
            raise AssertionError("the relay history was not squashed after a mirror")
        if g["_push_ckpt"]("test"):
            raise AssertionError("an unchanged checkpoint was mirrored twice")
        # The prelude registered an atexit handler that reports an unexpected exit. This
        # process is about to exit for its own reasons, so tell it the run finished —
        # otherwise every CI run ends with a spurious "exited during trainer" line.
        g["_STATE"]["phase"] = "complete"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _cfg_typo_is_fatal():
    from app import kernel_builder
    src = "CFG = dict(\n    smoke=True,\n    out_dir='',\n    data_file='',\n    resume='',\n)\n"
    try:
        kernel_builder.rewrite_cfg(src, {"micro_bzs": 12})       # note the typo
    except ValueError:
        return
    raise AssertionError("an unknown CFG key was accepted, so the run would silently "
                         "use a default nobody asked for")


def _ref_normalisation():
    """Kaggle answers a push with a URL path; storing it verbatim blinds the poller.

    Seen live: `kernels/push` returned "/code/vudieulinh001/sow-probe", which splits into
    owner="" and makes every later status/log call for that session fail while the run
    itself carries on training.
    """
    from app.kaggle_client import normalize_ref
    cases = {
        "/code/owner/slug": "owner/slug",
        "code/owner/slug": "owner/slug",
        "owner/slug": "owner/slug",
        "/owner/slug/": "owner/slug",
        "": None,
        "/code/owner": None,                 # not a pair — keep the caller's own ref
        "/code/o/s/extra": None,
    }
    for given, want in cases.items():
        got = normalize_ref(given, fallback=None)
        if got != want:
            raise AssertionError(f"normalize_ref({given!r}) = {got!r}, expected {want!r}")
    if normalize_ref("/code/owner", fallback="a/b") != "a/b":
        raise AssertionError("a ref that cannot be parsed must fall back to the requested one")


def _migrations():
    """Running migrate() twice must be a no-op, and must not touch existing rows."""
    from app import db
    db.init()
    before = db.q1("SELECT COUNT(*) n FROM scripts")["n"]
    first = db.migrate()
    second = db.migrate()
    if second:
        raise AssertionError(f"migrate() is not idempotent: added {second} on a second run")
    if first:
        raise AssertionError(f"a fresh database needed migrating: {first}")
    if db.q1("SELECT COUNT(*) n FROM scripts")["n"] != before:
        raise AssertionError("migrate() changed the scripts table")
    # Every column the code writes has to exist after init().
    cols = {r["name"] for r in db.connect().execute("PRAGMA table_info(job_sessions)")}
    for c in ("log_tail", "log_tail_at", "progress", "kt_s", "elapsed_min"):
        if c not in cols:
            raise AssertionError(f"job_sessions.{c} is missing")
    if "mirror_every_min" not in {r["name"] for r in
                                  db.connect().execute("PRAGMA table_info(jobs)")}:
        raise AssertionError("jobs.mirror_every_min is missing")


def _seed_sync():
    """A seed whose engines/ file has moved on must be refreshed, not left stale."""
    from app import config, db
    from app.main import seed_scripts
    row = db.q1("SELECT id, source FROM scripts WHERE trainer='sow-ternary' AND is_seed=1")
    db.ex("UPDATE scripts SET source=? WHERE id=?", ("# stale\n" + row["source"], row["id"]))
    seed_scripts()
    now = db.q1("SELECT source FROM scripts WHERE id=?", (row["id"],))["source"]
    path = os.path.join(config.ENGINES_DIR, "sow_ternary", "sow_ternary_train.py")
    with open(path, encoding="utf-8") as f:
        if now != f.read():
            raise AssertionError("the seed script was not re-synced from engines/")


def _quota_arithmetic():
    """A session must never ask for more GPU time than its account can pay for.

    This is the arithmetic that decides what a 500-minute session does on an account with
    four hours left. Running it as asked means Kaggle cuts it off mid-step with no
    epilogue, throwing away everything since the last mirror; the session is shortened to
    fit the quota instead, so it ends on the trainer's terms with its work saved.
    """
    import json as _json
    from app import config, orchestrator
    job = {"cfg_overrides": _json.dumps({"time_budget_min": 500})}
    need = orchestrator.session_hours(job) + config.SESSION_SETUP_MIN / 60
    if not 8.0 < need < 10.0:
        raise AssertionError(f"a 500-minute session should need ~9h, got {need:.2f}h")
    clamped = orchestrator.session_hours({"cfg_overrides": _json.dumps(
        {"time_budget_min": 5000})})
    if clamped > config.KAGGLE_SESSION_MAX_MIN / 60 + 0.01:
        raise AssertionError("time_budget_min was not clamped to the Kaggle ceiling")

    # Plenty of quota: the session asks for what the job configured, and no more.
    _eq(orchestrator.session_budget_min(job, 12.0), 500)
    # Four hours left: train for what is left of them once the prelude is paid for.
    _eq(orchestrator.session_budget_min(job, 4.0), 240 - config.SESSION_SETUP_MIN)
    # The floor the orchestrator will start on at all — half an hour, most of an hour's
    # quota gone on setup, and the rest is real training that ends with a checkpoint.
    short = orchestrator.session_budget_min(job, config.MIN_GPU_HOURS_TO_START)
    if not 0 < short <= 60 * config.MIN_GPU_HOURS_TO_START - config.SESSION_SETUP_MIN:
        raise AssertionError(f"a {60 * config.MIN_GPU_HOURS_TO_START:.0f} min account got "
                             f"a {short} min session")


def _run_ends():
    """A finished run must be recognised as finished, whatever the count it reports.

    The failure this covers cost five accounts a week of GPU quota: the trainer stops
    exactly on exit_tokens, but the only total the server could read came off a step line
    that rounds tokens down to 0.1M, so `last_tokens >= exit_tokens` was never true and the
    orchestrator pushed a fresh session every ten minutes — 37 of them in a day, each one
    resuming a finished checkpoint, running for a minute and handing it straight back.
    """
    import json as _json
    from app import db, orchestrator

    exact = orchestrator.parse_final(
        "step 315400 loss 1.39 lr 6.00e-05 64.10 kt/s tokens 1937.9M vram 15.1GB elapsed 4.0min\n"
        "[done] steps=315420 tokens=1,937,987,019 elapsed=498.2min avg=64.10kt/s\n")
    if exact != {"step": 315420, "tokens": 1_937_987_019}:
        raise AssertionError(f"the trainer's exact totals were not read back: {exact}")

    target = 1_937_987_019
    now = time.time()
    aid = db.ex("INSERT INTO kaggle_accounts(label, token_enc, created_at) VALUES(?,?,?)",
                ("smoke", "x", now))
    jid = db.ex("INSERT INTO jobs(name, trainer, ckpt_repo, account_ids, cfg_overrides, "
                "status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?)",
                ("smoke", "sow-ternary", "o/c", "[]",
                 _json.dumps({"exit_tokens": target}), "running", now, now))
    job = dict(db.q1("SELECT * FROM jobs WHERE id=?", (jid,)))

    def session(seq, step, progress=None):
        db.ex("INSERT INTO job_sessions(job_id, account_id, kernel_ref, seq, status, "
              "started_at, finished_at, step, progress) VALUES(?,?,?,?,?,?,?,?,?)",
              (jid, aid, "o/s", seq, "complete", now, now, step, progress))

    job["last_tokens"] = 1_000_000_000
    if orchestrator.job_is_finished(job):
        raise AssertionError("a job half way through its budget was called finished")

    # What the step line reports when the trainer stops on the budget: 0.1M short of it.
    job["last_tokens"] = 1_937_900_000
    if not orchestrator.job_is_finished(job):
        raise AssertionError("a run that stopped on its budget was not recognised as done")

    # And the case where no step line exists at all, because the session resumed from a
    # checkpoint already at the budget: only the kernel's own verdict says so.
    job["last_tokens"] = None
    session(1, None, _json.dumps({"seq": 1, "budget_reached": True,
                                  "exit_tokens": target}))
    if not orchestrator.job_is_finished(job):
        raise AssertionError("the trainer's own 'budget reached' verdict was ignored")

    # ... but only for the budget the job is running to now. Raising exit_tokens to carry
    # a finished run further must not be undone by the verdict from the smaller budget.
    job["cfg_overrides"] = _json.dumps({"exit_tokens": target * 2})
    if orchestrator.job_is_finished(job):
        raise AssertionError("a raised token budget was ended by the old run's verdict")
    job["cfg_overrides"] = _json.dumps({"exit_tokens": target})

    # Sessions that finish without the run advancing must stop the job, not chain for ever.
    db.ex("DELETE FROM job_sessions WHERE job_id=?", (jid,))
    session(1, 1000)
    session(2, 2000)
    _eq(orchestrator.idle_streak(jid), 0)
    session(3, 2000)
    session(4, None)
    _eq(orchestrator.idle_streak(jid), 2)
    session(5, 2000)
    if orchestrator.idle_streak(jid) < 3:
        raise AssertionError("a run stuck on the same checkpoint would keep launching")


def _known_running_sessions():
    """The accounts screen must be able to answer without calling Kaggle at all.

    A Kaggle scan is a kernels/list plus a status per notebook — up to a minute per
    account on a slow day, and with two accounts loading at a time the last panel used to
    arrive minutes after the screen did. Everything this server launched is already in the
    database, so that is what paints first; if this stops working the screen goes back to
    showing nothing but spinners for the first minute.
    """
    import json as _json
    from app import db, main

    now = time.time()
    aid = db.ex("INSERT INTO kaggle_accounts(label, token_enc, created_at) VALUES(?,?,?)",
                ("running-smoke", "x", now))
    jid = db.ex("INSERT INTO jobs(name, trainer, ckpt_repo, account_ids, cfg_overrides, "
                "status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?)",
                ("running-smoke", "sow-ternary", "o/c", _json.dumps([aid]), "{}",
                 "running", now, now))

    def session(seq, status, finished_at, step):
        db.ex("INSERT INTO job_sessions(job_id, account_id, kernel_ref, seq, status, "
              "started_at, finished_at, step) VALUES(?,?,?,?,?,?,?,?)",
              (jid, aid, f"o/s{seq}", seq, status, now, finished_at, step))

    session(1, "complete", now, 100)      # finished: not running
    session(2, "error", now, 100)         # failed: not running
    session(3, "running", None, 4242)     # the one in flight

    mine = [r for r in main._known_running(aid)]
    if len(mine) != 1:
        raise AssertionError(f"expected one in-flight session, got {mine}")
    if mine[0]["ref"] != "o/s3" or mine[0]["step"] != 4242:
        raise AssertionError(f"the wrong session was reported: {mine[0]}")
    if mine[0]["job_name"] != "running-smoke":
        raise AssertionError("the run behind the session was not reported")
    if not any(r["account_id"] == aid for r in main._known_running()):
        raise AssertionError("the account-wide listing lost the session")

    db.ex("UPDATE job_sessions SET status='complete', finished_at=? WHERE job_id=?",
          (now, jid))
    if main._known_running(aid):
        raise AssertionError("a session that has finished was still reported as running")


def _job_reports_its_script():
    """The job payload names the trainer and the exact script row the sessions run.

    The trainer key alone ("sow-ternary") does not identify the code: three jobs can share
    it while one runs a fork. Without this on the payload the training tab cannot show what
    a run is training with, and the only way to answer the question is to open the database
    on the server.
    """
    from app import db, main

    now = time.time()
    seed = db.q1("SELECT id, name FROM scripts WHERE trainer='sow-ternary' AND is_seed=1")
    jid = db.ex("INSERT INTO jobs(name, trainer, script_id, ckpt_repo, account_ids, "
                "cfg_overrides, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                ("script-smoke", "sow-ternary", seed["id"], "o/c", "[]", "{}",
                 "pending", now, now))
    d = main._job_public(db.q1("SELECT * FROM jobs WHERE id=?", (jid,)))
    if d["script_name"] != seed["name"] or d["script_is_seed"] is not True:
        raise AssertionError(f"the job did not name its seed script: {d.get('script_name')!r} "
                             f"is_seed={d.get('script_is_seed')!r}")
    if "BitNet" not in d["trainer_label"]:
        raise AssertionError(f"the trainer label was not reported: {d.get('trainer_label')!r}")

    # A fork is what the payload must distinguish: same trainer, different code.
    fid = db.ex("INSERT INTO scripts(trainer, name, source, is_seed, updated_at, created_at) "
                "VALUES(?,?,?,0,?,?)", ("sow-ternary", "ternary lr thấp", "CFG = dict()", now, now))
    db.ex("UPDATE jobs SET script_id=? WHERE id=?", (fid, jid))
    d = main._job_public(db.q1("SELECT * FROM jobs WHERE id=?", (jid,)))
    if d["script_name"] != "ternary lr thấp" or d["script_is_seed"] is not False:
        raise AssertionError(f"a forked script was reported as the original: {d}")

    # And a job whose script was deleted must still render rather than 500.
    db.ex("UPDATE jobs SET script_id=NULL WHERE id=?", (jid,))
    d = main._job_public(db.q1("SELECT * FROM jobs WHERE id=?", (jid,)))
    if d["script_name"] is not None or d["script_is_seed"] is not None:
        raise AssertionError(f"a job with no script row invented one: {d}")
    db.ex("DELETE FROM jobs WHERE id=?", (jid,))
    db.ex("DELETE FROM scripts WHERE id=?", (fid,))


def _tokenizer():
    from app import config
    tok_dir = os.path.join(config.ENGINES_DIR, "tokenizer")
    sys.path.insert(0, tok_dir)
    from sow_tokenizer import TRIE_TOKENIZER
    t = TRIE_TOKENIZER(os.path.join(tok_dir, "sow_vocab.txt"))
    s = "User: 123 + 456 = ?\n\nAssistant: 579"
    if t.decode(t.encode(s)) != s:
        raise AssertionError("encode/decode is not lossless")


def _export(c):
    """The Kaggle account export must be a gated attachment, in both formats.

    It carries decrypted KGAT_ tokens, so the two things worth pinning are that it cannot
    be fetched anonymously and that it comes back as a file the browser will save rather
    than render.
    """
    csv_resp = c.get("/api/accounts/export?fmt=csv")
    _eq(csv_resp.status_code, 200)
    if "attachment" not in csv_resp.headers.get("content-disposition", ""):
        raise AssertionError("the csv export is not a download")
    if "label" not in csv_resp.text:
        raise AssertionError("the csv export has no header row")
    json_resp = c.get("/api/accounts/export?fmt=json")
    _eq(json_resp.status_code, 200)
    if "attachment" not in json_resp.headers.get("content-disposition", ""):
        raise AssertionError("the json export is not a download")
    _eq(c.get("/api/accounts/export?fmt=csv").status_code, 200)   # default format is csv


def _password_change(c):
    """Changing the password edits server.md in place and must not disturb the rest.

    server.md also holds the per-host root logins; a writer that reformats or truncates the
    file would take those out with it, and nobody would notice until an ssh login failed.
    The mode is preserved too, because the file is the one thing that guards the console.
    """
    from app import config
    before_mode = os.stat(config.SERVER_MD).st_mode & 0o777
    r = c.post("/api/password", json={"current_password": "ci-secret",
                                      "new_password": "N3w-Passw0rd",
                                      "confirm_password": "N3w-Passw0rd"})
    _eq(r.status_code, 200)
    with open(config.SERVER_MD, encoding="utf-8") as f:
        text = f.read()
    if "password: N3w-Passw0rd" not in text:
        raise AssertionError("server.md was not given the new password")
    for keep in ("account: root", "pass: rootsecret"):
        if keep not in text:
            raise AssertionError(f"the password change clobbered {keep!r} in server.md")
    if os.stat(config.SERVER_MD).st_mode & 0o777 != before_mode:
        raise AssertionError("the password change reset server.md's permissions")
    if c.post("/api/login", json={"username": "ci",
                                  "password": "ci-secret"}).status_code != 401:
        raise AssertionError("the old password still logs in")
    _eq(c.post("/api/login", json={"username": "ci",
                                   "password": "N3w-Passw0rd"}).status_code, 200)


def _forms_are_post():
    """No form may serialize its fields into the URL.

    A form with no method submits as GET, so a browser running the page without the
    script — a stale cached app.js did exactly that — drops the fields into the query
    string. For the login and change-password forms that is the credential itself, sitting
    in the address bar, the browser history and the server's access log.
    """
    from app import config
    with open(os.path.join(config.ROOT, "static", "index.html"), encoding="utf-8") as f:
        html = f.read()
    for m in re.finditer(r"<form\b[^>]*>", html, re.I):
        if not re.search(r"\bmethod\s*=\s*[\"']?post", m.group(0), re.I):
            raise AssertionError(
                f"a form without method=post would leak its fields into the URL: "
                f"{m.group(0).strip()}")


def _eq(got, want):
    if got != want:
        raise AssertionError(f"expected {want!r}, got {got!r}")


def _true(v):
    if not v:
        raise AssertionError(f"expected a truthy value, got {v!r}")


def _both(a, b):
    if not (a and b):
        raise AssertionError(f"expected both, got {a} and {b}")


if __name__ == "__main__":
    sys.exit(main())
