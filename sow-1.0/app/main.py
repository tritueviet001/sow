"""sow-v1.1 — web console for training the three son-of-wall models on Kaggle GPUs.

Three areas, matching the three things this exists to do:

  /api/accounts   Kaggle accounts: notebooks, datasets, GPU quota, running sessions
  /api/jobs       training runs: pick a script, a dataset and a set of accounts, then
                  let the orchestrator chain sessions across them
  /api/infer      run the newest checkpoint on the CPU and report tokens/second
"""
import csv
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import Body, Cookie, Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import (config, db, hf_client, inference, kernel_builder, logging_setup,
               orchestrator, security)
from .kaggle_client import KaggleClient, KaggleError, is_running

app = FastAPI(title="sow-v1.1", docs_url=None, redoc_url=None)

STATIC = os.path.join(config.ROOT, "static")
log = logging_setup.get("api")


# --------------------------------------------------------------------------------------
# startup
# --------------------------------------------------------------------------------------

def seed_scripts():
    """Keep one read-only copy of each trainer in the database, matching engines/.

    Seeded on first boot, and *re-synced on every boot*: engines/ is the upstream copy of
    the trainer from the son-of-wall repo, and a fix made there (the resume fail-fast, the
    VRAM leak on the resume path) has to reach the runs this server pushes. The seed rows
    are read-only in the UI — editing means forking a copy — so refreshing them cannot
    throw away anyone's edits, and a fork keeps whatever it was forked from.
    """
    now = time.time()
    for key, spec in config.TRAINERS.items():
        path = os.path.join(config.ENGINES_DIR, spec["dir"], spec["train"])
        if not os.path.exists(path):
            log.warning("engine %s missing: %s", key, path)
            continue
        with open(path, encoding="utf-8") as f:
            src = f.read()
        row = db.q1("SELECT id, source FROM scripts WHERE trainer=? AND is_seed=1", (key,))
        if not row:
            db.ex("INSERT INTO scripts(trainer, name, source, is_seed, updated_at, created_at) "
                  "VALUES(?,?,?,1,?,?)", (key, f"{spec['label']} (original)", src, now, now))
            log.info("seeded %s from %s (%d bytes)", key, path, len(src))
        elif row["source"] != src:
            db.ex("UPDATE scripts SET source=?, updated_at=? WHERE id=?",
                  (src, now, row["id"]))
            log.info("re-synced the %s original from engines/ (%d -> %d chars); "
                     "jobs using it pick the new source up on their next session",
                     key, len(row["source"]), len(src))
            for j in db.q("SELECT id FROM jobs WHERE script_id=?", (row["id"],)):
                db.log_job(j["id"], f"the {key} original was updated from engines/ on "
                                    "deploy — the next session uses the new source",
                           source="api")
        else:
            log.info("%s original already matches engines/ (%d chars)", key, len(src))


@app.on_event("startup")
def _startup():
    logging_setup.setup()
    log.info("starting sow-v1.1 rev=%s data_dir=%s", config.git_revision(), config.DATA_DIR)
    db.init()
    seed_scripts()
    orchestrator.start()
    log.info("startup complete: %s", json.dumps(orchestrator.status(), default=str))


@app.on_event("shutdown")
def _shutdown():
    log.info("shutting down")
    orchestrator.stop()


# --------------------------------------------------------------------------------------
# auth
# --------------------------------------------------------------------------------------

COOKIE = "sow_session"


def require_user(sow_session: str = Cookie(default=None)):
    user = security.session_user(sow_session)
    if not user:
        raise HTTPException(401, "not signed in")
    return user


@app.post("/api/login")
def login(resp: Response, body: dict = Body(...)):
    username = str(body.get("username") or "")
    password = str(body.get("password") or "")
    if not security.check_login(username, password):
        # A uniform message: telling the caller which half was wrong would let it
        # enumerate the username.
        raise HTTPException(401, "sai tên đăng nhập hoặc mật khẩu")
    token = security.new_session(username)
    resp.set_cookie(COOKIE, token, httponly=True, samesite="lax",
                    secure=config.SECURE_COOKIE,
                    max_age=config.SESSION_TTL_SEC, path="/")
    return {"ok": True, "username": username}


@app.post("/api/logout")
def logout(resp: Response, sow_session: str = Cookie(default=None)):
    security.drop_session(sow_session)
    resp.delete_cookie(COOKIE, path="/", secure=config.SECURE_COOKIE, samesite="lax")
    return {"ok": True}


@app.post("/api/password")
def change_password(body: dict = Body(...), sow_session: str = Cookie(default=None),
                    user: str = Depends(require_user)):
    """Change the web login password and log every other session out.

    The password lives in server.md, not the database, so this rewrites that file in
    place. server.md is only ever read at login, so nothing else has to be invalidated —
    but the other sessions were opened with the old password, so they go.
    """
    current = str(body.get("current_password") or "")
    new = str(body.get("new_password") or "")
    confirm = str(body.get("confirm_password") or "")
    if not security.check_login(user, current):
        raise HTTPException(401, "mật khẩu hiện tại không đúng")
    # server.md stores the value as a single whitespace-free token, so reject anything
    # that could not be read back out again.
    if len(new) < 8:
        raise HTTPException(400, "mật khẩu mới phải từ 8 ký tự trở lên")
    if any(ch.isspace() for ch in new):
        raise HTTPException(400, "mật khẩu mới không được chứa khoảng trắng")
    if new != confirm:
        raise HTTPException(400, "xác nhận mật khẩu không khớp")
    try:
        config.write_login_password(new)
    except OSError as e:
        raise HTTPException(500, f"không ghi được {config.SERVER_MD}: {e}") from e
    security.drop_other_sessions(sow_session)
    return {"ok": True}


@app.get("/api/health")
def health():
    """Unauthenticated liveness probe.

    Reports the commit being served so a deploy can confirm the new code is live rather
    than trusting that ssh exited cleanly. Deliberately carries nothing else.
    """
    st = orchestrator.status()
    return {"ok": True, "revision": config.git_revision(),
            "orchestrator": st["running"], "orchestrator_healthy": st["healthy"],
            "seconds_since_last_tick": st["seconds_since_last_tick"]}


@app.get("/api/logs")
def app_log(limit: int = 300, level: str = None, q: str = None,
            _: str = Depends(require_user)):
    """The server's own log file, oldest line first.

    The journal has the same lines, but reaching it means ssh and sudo; this is the same
    information for whoever is already looking at the console.
    """
    lines = logging_setup.tail(limit=limit, level=level, needle=q)
    return {"path": logging_setup.LOG_PATH, "lines": lines,
            "level": (level or os.environ.get("SOW_LOG_LEVEL", "INFO")).upper()}


@app.get("/api/orchestrator")
def orchestrator_status(_: str = Depends(require_user)):
    """Is the background loop actually working, and with what settings."""
    return orchestrator.status()


@app.post("/api/orchestrator/tick")
def orchestrator_tick(_: str = Depends(require_user)):
    """Run a pass now. Returns immediately; the pass itself is on the loop's thread."""
    orchestrator.kick()
    log.info("manual orchestrator kick")
    return orchestrator.status()


@app.get("/api/me")
def me(sow_session: str = Cookie(default=None)):
    user = security.session_user(sow_session)
    return {"user": user, "orchestrator": orchestrator.status()}


# --------------------------------------------------------------------------------------
# 1. Kaggle accounts
# --------------------------------------------------------------------------------------

def _account_public(r):
    d = dict(r)
    d.pop("token_enc", None)
    d["token_masked"] = security.mask(security.decrypt(r["token_enc"]))
    total, used = r["gpu_total_s"], r["gpu_used_s"]
    if total is not None and used is not None:
        d["gpu_free_hours"] = round(max(0.0, (total - used) / 3600), 2)
        d["gpu_used_hours"] = round(used / 3600, 2)
        d["gpu_total_hours"] = round(total / 3600, 2)
    return d


def _account_or_404(aid):
    r = db.q1("SELECT * FROM kaggle_accounts WHERE id=?", (aid,))
    if not r:
        raise HTTPException(404, "không tìm thấy tài khoản Kaggle")
    return r


@app.get("/api/accounts")
def list_accounts(_: str = Depends(require_user)):
    return [_account_public(r) for r in
            db.q("SELECT * FROM kaggle_accounts ORDER BY id")]


@app.get("/api/accounts/export")
def export_accounts(fmt: str = Query("csv"), _: str = Depends(require_user)):
    """Download every Kaggle account, tokens decrypted, as a CSV or JSON attachment.

    Unlike /api/accounts this deliberately carries the live KGAT_ token: the point is a
    portable backup, so a masked token would be useless. The file is therefore as
    sensitive as data/secret.key and is only ever returned over an authenticated session.
    """
    items = []
    for r in db.q("SELECT * FROM kaggle_accounts ORDER BY id"):
        d = _account_public(r)                          # drops token_enc, adds token_masked
        d["token"] = security.decrypt(r["token_enc"])
        items.append(d)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if fmt == "json":
        return Response(json.dumps(items, ensure_ascii=False, indent=2),
                        media_type="application/json; charset=utf-8",
                        headers={"Content-Disposition":
                                 f'attachment; filename="kaggle-accounts-{stamp}.json"'})
    fields = ["id", "label", "username", "token", "token_masked", "enabled",
              "gpu_free_hours", "gpu_used_hours", "gpu_total_hours",
              "quota_reset", "last_sync", "last_error", "created_at"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, restval="", extrasaction="ignore")
    w.writeheader()
    w.writerows(items)
    # The BOM is for Excel: without it a Vietnamese label reads as mojibake.
    return Response("\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition":
                             f'attachment; filename="kaggle-accounts-{stamp}.csv"'})


@app.post("/api/accounts")
def add_account(body: dict = Body(...), _: str = Depends(require_user)):
    token = str(body.get("token") or "").strip()
    label = str(body.get("label") or "").strip()
    if not token:
        raise HTTPException(400, "thiếu Kaggle token")
    client = KaggleClient(token)
    try:
        username = body.get("username") or client.whoami()
        quota = client.quota()
    except KaggleError as e:
        raise HTTPException(400, f"Kaggle từ chối token này: {e}") from e
    aid = db.ex(
        "INSERT INTO kaggle_accounts(label, username, token_enc, gpu_used_s, gpu_total_s, "
        "quota_reset, last_sync, created_at) VALUES(?,?,?,?,?,?,?,?)",
        (label or username or "kaggle", username, security.encrypt(token),
         quota["gpu_used_s"], quota["gpu_total_s"], quota["refresh_time"],
         time.time(), time.time()))
    return _account_public(_account_or_404(aid))


@app.patch("/api/accounts/{aid}")
def update_account(aid: int, body: dict = Body(...), _: str = Depends(require_user)):
    r = _account_or_404(aid)
    if "label" in body:
        db.ex("UPDATE kaggle_accounts SET label=? WHERE id=?", (str(body["label"]), aid))
    if "username" in body:
        db.ex("UPDATE kaggle_accounts SET username=? WHERE id=?", (str(body["username"]), aid))
    if "enabled" in body:
        db.ex("UPDATE kaggle_accounts SET enabled=? WHERE id=?", (1 if body["enabled"] else 0, aid))
    if body.get("token"):
        db.ex("UPDATE kaggle_accounts SET token_enc=? WHERE id=?",
              (security.encrypt(str(body["token"]).strip()), aid))
    del r
    return _account_public(_account_or_404(aid))


@app.delete("/api/accounts/{aid}")
def delete_account(aid: int, _: str = Depends(require_user)):
    _account_or_404(aid)
    used = db.q("SELECT id, name FROM jobs WHERE status IN ('running','pending')")
    for j in used:
        job = db.q1("SELECT account_ids FROM jobs WHERE id=?", (j["id"],))
        if aid in json.loads(job["account_ids"]):
            raise HTTPException(409, f"tài khoản đang được job '{j['name']}' sử dụng")
    db.ex("DELETE FROM kaggle_accounts WHERE id=?", (aid,))
    return {"ok": True}


@app.post("/api/accounts/{aid}/sync")
def sync_account(aid: int, _: str = Depends(require_user)):
    r = _account_or_404(aid)
    free = orchestrator.refresh_quota(r)
    if free < 0:
        raise HTTPException(502, _account_or_404(aid)["last_error"] or "sync thất bại")
    return _account_public(_account_or_404(aid))


@app.get("/api/accounts/{aid}/notebooks")
def account_notebooks(aid: int, page: int = 1, page_size: int = 50,
                      visibility: str = Query("all", pattern="^(all|private|public)$"),
                      detail: bool = True, _: str = Depends(require_user)):
    """Notebooks newest-run-first.

    `kernels/list` leaves isPrivate unset, so when `detail` is on each row is topped up
    from `kernels/pull`. That is one request per notebook, which is why it can be turned
    off for a fast first paint.
    """
    r = _account_or_404(aid)
    client = orchestrator.account_client(r)
    try:
        rows = client.list_kernels(page=page, page_size=page_size, sort_by="dateRun")
    except KaggleError as e:
        raise HTTPException(502, str(e)) from e

    out = []
    for k in rows or []:
        ref = k.get("ref") or ""
        owner, _, slug = ref.partition("/")
        item = {
            "ref": ref, "owner": owner, "slug": slug,
            "title": k.get("title"), "last_run": k.get("lastRunTime"),
            "is_private": None, "enable_gpu": None, "version": None, "datasets": [],
            "run_status": None,
        }
        if detail and slug:
            try:
                m = client.kernel_meta(owner, slug)
                item.update(
                    is_private=m.get("isPrivate"),
                    enable_gpu=m.get("enableGpu"),
                    version=m.get("currentVersionNumber"),
                    datasets=m.get("datasetDataSources") or [],
                    kernel_type=m.get("kernelType"),
                )
            except KaggleError:
                pass
        out.append(item)

    if visibility != "all" and detail:
        want = visibility == "private"
        out = [o for o in out if o["is_private"] is want]
    return {"items": out, "page": page, "count": len(out)}


def _known_running(aid=None):
    """Sessions this server believes are in flight, straight from the database.

    Costs nothing and answers instantly, which is the point: the Kaggle scan below takes
    tens of seconds, and for a session this server launched itself the answer is already
    known — the orchestrator wrote it down when it pushed the kernel and has been polling
    it since. Anything started outside this server is invisible here, which is what the
    scan is for.
    """
    holes = ",".join("?" * len(orchestrator.TERMINAL))
    where = f"s.finished_at IS NULL AND LOWER(s.status) NOT IN ({holes})"
    args = list(orchestrator.TERMINAL)
    if aid is not None:
        where += " AND s.account_id=?"
        args.append(aid)
    rows = db.q(f"SELECT s.*, j.name AS job_name FROM job_sessions s "
                f"JOIN jobs j ON j.id = s.job_id WHERE {where} ORDER BY s.started_at DESC",
                tuple(args))
    return [{"account_id": s["account_id"], "job_id": s["job_id"], "job_name": s["job_name"],
             "ref": s["kernel_ref"], "seq": s["seq"], "status": s["status"],
             "step": s["step"], "tokens": s["tokens"], "loss": s["loss"],
             "started_at": s["started_at"], "last_poll": s["last_poll"],
             "elapsed_min": s["elapsed_min"]} for s in rows]


@app.get("/api/running-sessions")
def running_sessions(_: str = Depends(require_user)):
    """Every account's in-flight session as the server knows it, in one cheap call.

    The accounts screen paints this first so the question it exists to answer — which
    account is running right now — is on screen immediately, then replaces each panel
    with the Kaggle scan when that lands.
    """
    return {"items": _known_running()}


@app.get("/api/accounts/{aid}/sessions")
def account_sessions(aid: int, scan: int = 12, _: str = Depends(require_user)):
    """Which notebooks are running right now.

    Kaggle has no "list my running sessions" endpoint, so the N most recently run
    notebooks are polled for status; anything queued or running is reported. `scan`
    bounds the cost — a notebook that has not been touched in a while is not running.

    The statuses are fetched on a small thread pool: they are one independent request
    each, and serially they were the whole cost of this call.
    """
    r = _account_or_404(aid)
    client = orchestrator.account_client(r)
    client.timeout = config.SESSION_SCAN_TIMEOUT_S
    try:
        rows = client.list_kernels(page_size=max(1, min(scan, 50)), sort_by="dateRun")
    except KaggleError as e:
        raise HTTPException(502, str(e)) from e

    scanned = [k for k in (rows or []) if "/" in (k.get("ref") or "")]

    def status_of(k):
        owner, slug = k["ref"].split("/", 1)
        try:
            return client.kernel_status(owner, slug)
        except KaggleError as e:
            # One unreachable notebook must not cost the whole panel; it reads as
            # not-running, which is what an unknown status means here.
            log.warning("kernels/status %s failed: %s", k["ref"], e)
            return {"status": "unknown"}

    with ThreadPoolExecutor(max_workers=max(1, config.SESSION_SCAN_WORKERS)) as pool:
        statuses = list(pool.map(status_of, scanned))

    known = {s["ref"]: s for s in _known_running(aid)}
    running, unreadable = [], 0
    for k, st in zip(scanned, statuses):
        status = st.get("status") or ""
        if not status:
            # Kaggle answered with something that is not a status — a 429 most often.
            # Counted and reported rather than swallowed: it is the difference between
            # "nothing is running" and "we could not tell".
            unreadable += 1
        if is_running(status):
            ref = k["ref"]
            running.append({"ref": ref, "status": status, "last_run": k.get("lastRunTime"),
                            "title": k.get("title"), "job": known.get(ref)})
    # `known` goes back too. A session this server launched can be missing from the scan —
    # throttled status, or simply pushed further down the profile than `scan` reaches — and
    # a panel that says "nothing running" under a header pill that says otherwise is worse
    # than one that admits Kaggle has not confirmed it yet.
    return {"running": running, "checked": len(scanned), "unreadable": unreadable,
            "known": list(known.values())}


@app.get("/api/accounts/{aid}/datasets")
def account_datasets(aid: int, page: int = 1,
                     visibility: str = Query("all", pattern="^(all|private|public)$"),
                     _: str = Depends(require_user)):
    r = _account_or_404(aid)
    client = orchestrator.account_client(r)
    owner = r["username"] or client.whoami()
    if not owner:
        raise HTTPException(400, "chưa biết username Kaggle của tài khoản này")
    try:
        rows = client.list_datasets(owner, page=page, sort_by="updated")
    except KaggleError as e:
        raise HTTPException(502, str(e)) from e
    out = [{
        "ref": d.get("ref"), "title": d.get("title"),
        "is_private": d.get("isPrivate"),
        "last_updated": d.get("lastUpdated"),
        "size_bytes": d.get("totalBytes"),
        "version": d.get("currentVersionNumber"),
        "url": d.get("url"),
    } for d in (rows or [])]
    if visibility != "all":
        want = visibility == "private"
        out = [o for o in out if o["is_private"] is want]
    return {"items": out, "page": page, "count": len(out)}


@app.delete("/api/accounts/{aid}/datasets/{owner}/{slug}")
def delete_dataset(aid: int, owner: str, slug: str, _: str = Depends(require_user)):
    r = _account_or_404(aid)
    client = orchestrator.account_client(r)
    try:
        client.delete_dataset(owner, slug)
    except KaggleError as e:
        raise HTTPException(502, str(e)) from e
    return {"ok": True, "deleted": f"{owner}/{slug}"}


@app.delete("/api/accounts/{aid}/notebooks/{owner}/{slug}")
def delete_notebook(aid: int, owner: str, slug: str, _: str = Depends(require_user)):
    r = _account_or_404(aid)
    client = orchestrator.account_client(r)
    st = client.kernel_status(owner, slug)
    if is_running(st.get("status") or ""):
        raise HTTPException(409, "notebook đang chạy — hãy đợi hoặc huỷ session trước")
    try:
        client.delete_kernel(owner, slug)
    except KaggleError as e:
        raise HTTPException(502, str(e)) from e
    return {"ok": True, "deleted": f"{owner}/{slug}"}


@app.get("/api/accounts/{aid}/notebooks/{owner}/{slug}/log")
def notebook_log(aid: int, owner: str, slug: str, tail: int = 300,
                 _: str = Depends(require_user)):
    r = _account_or_404(aid)
    client = orchestrator.account_client(r)
    try:
        return PlainTextResponse(client.kernel_log(owner, slug, tail=tail))
    except KaggleError as e:
        raise HTTPException(502, str(e)) from e


# --------------------------------------------------------------------------------------
# 2a. Hugging Face tokens and data sources
# --------------------------------------------------------------------------------------

def _hf_public(r):
    d = dict(r)
    d.pop("token_enc", None)
    d["token_masked"] = security.mask(security.decrypt(r["token_enc"]))
    return d


@app.get("/api/hf-tokens")
def list_hf_tokens(_: str = Depends(require_user)):
    return [_hf_public(r) for r in db.q("SELECT * FROM hf_tokens ORDER BY id")]


@app.post("/api/hf-tokens")
def add_hf_token(body: dict = Body(...), _: str = Depends(require_user)):
    token = str(body.get("token") or "").strip()
    if not token:
        raise HTTPException(400, "thiếu Hugging Face token")
    try:
        who = hf_client.whoami(token)
    except hf_client.HFError as e:
        raise HTTPException(400, f"Hugging Face từ chối token này: {e}") from e
    tid = db.ex("INSERT INTO hf_tokens(label, token_enc, hf_user, created_at) VALUES(?,?,?,?)",
                (str(body.get("label") or who["name"] or "hf"), security.encrypt(token),
                 who["name"], time.time()))
    return _hf_public(db.q1("SELECT * FROM hf_tokens WHERE id=?", (tid,)))


@app.delete("/api/hf-tokens/{tid}")
def delete_hf_token(tid: int, _: str = Depends(require_user)):
    inuse = db.q1("SELECT name FROM jobs WHERE hf_token_id=? AND status IN "
                  "('running','pending')", (tid,))
    if inuse:
        raise HTTPException(409, f"token đang được job '{inuse['name']}' sử dụng")
    db.ex("DELETE FROM hf_tokens WHERE id=?", (tid,))
    return {"ok": True}


@app.get("/api/hf-tokens/{tid}/files")
def hf_repo_files(tid: int, repo_id: str, repo_type: str = "dataset",
                  _: str = Depends(require_user)):
    """List a repo's files so the .bin/.idx pair can be picked rather than typed."""
    r = db.q1("SELECT token_enc FROM hf_tokens WHERE id=?", (tid,))
    if not r:
        raise HTTPException(404, "không tìm thấy token")
    try:
        files = hf_client.list_repo_files(repo_id, token=security.decrypt(r["token_enc"]),
                                          repo_type=repo_type)
    except hf_client.HFError as e:
        raise HTTPException(502, str(e)) from e
    bins = [f for f in files if f["path"].endswith(".bin")]
    idxs = [f for f in files if f["path"].endswith(".idx")]
    return {"all": files, "bin": bins, "idx": idxs}


@app.get("/api/datasources")
def list_datasources(_: str = Depends(require_user)):
    return db.rows_to_dicts(db.q(
        "SELECT d.*, h.label AS hf_label FROM datasources d "
        "LEFT JOIN hf_tokens h ON h.id = d.hf_token_id ORDER BY d.id"))


@app.post("/api/datasources")
def add_datasource(body: dict = Body(...), _: str = Depends(require_user)):
    repo_id = str(body.get("repo_id") or "").strip()
    bin_path = str(body.get("bin_path") or "").strip()
    if not repo_id or "/" not in repo_id:
        raise HTTPException(400, "repo_id phải có dạng owner/name")
    if not bin_path.endswith(".bin"):
        raise HTTPException(400, "bin_path phải là một file .bin")
    idx_path = str(body.get("idx_path") or "").strip() or None
    if idx_path and not idx_path.endswith(".idx"):
        raise HTTPException(400, "idx_path phải là một file .idx")
    did = db.ex(
        "INSERT INTO datasources(label, hf_token_id, repo_id, repo_type, bin_path, "
        "idx_path, created_at) VALUES(?,?,?,?,?,?,?)",
        (str(body.get("label") or bin_path), body.get("hf_token_id"), repo_id,
         str(body.get("repo_type") or "dataset"), bin_path, idx_path, time.time()))
    return db.q1("SELECT * FROM datasources WHERE id=?", (did,))


@app.delete("/api/datasources/{did}")
def delete_datasource(did: int, _: str = Depends(require_user)):
    inuse = db.q1("SELECT name FROM jobs WHERE datasource_id=? AND status IN "
                  "('running','pending')", (did,))
    if inuse:
        raise HTTPException(409, f"dataset đang được job '{inuse['name']}' sử dụng")
    db.ex("DELETE FROM datasources WHERE id=?", (did,))
    return {"ok": True}


# --------------------------------------------------------------------------------------
# 2b. training scripts
# --------------------------------------------------------------------------------------

@app.get("/api/trainers")
def list_trainers(_: str = Depends(require_user)):
    return [{"key": k, **{kk: vv for kk, vv in v.items()
                          if kk in ("label", "desc", "bitnet")}}
            for k, v in config.TRAINERS.items()]


@app.get("/api/scripts")
def list_scripts(trainer: str = None, _: str = Depends(require_user)):
    sql = "SELECT id, trainer, name, is_seed, updated_at, created_at, LENGTH(source) AS size FROM scripts"
    args = ()
    if trainer:
        sql += " WHERE trainer=?"
        args = (trainer,)
    return db.rows_to_dicts(db.q(sql + " ORDER BY trainer, id", args))


@app.get("/api/scripts/{sid}")
def get_script(sid: int, _: str = Depends(require_user)):
    r = db.q1("SELECT * FROM scripts WHERE id=?", (sid,))
    if not r:
        raise HTTPException(404, "không tìm thấy script")
    return dict(r)


@app.post("/api/scripts")
def create_script(body: dict = Body(...), _: str = Depends(require_user)):
    """Fork an existing script, or start one from a trainer's original source."""
    trainer = str(body.get("trainer") or "")
    if trainer not in config.TRAINERS:
        raise HTTPException(400, f"trainer không hợp lệ: {trainer}")
    source = body.get("source")
    if source is None:
        base = db.q1("SELECT source FROM scripts WHERE trainer=? AND is_seed=1", (trainer,))
        if not base:
            raise HTTPException(400, "không có bản gốc để fork")
        source = base["source"]
    _validate_script(source)
    now = time.time()
    sid = db.ex("INSERT INTO scripts(trainer, name, source, is_seed, updated_at, created_at) "
                "VALUES(?,?,?,0,?,?)",
                (trainer, str(body.get("name") or f"{trainer} copy"), source, now, now))
    return get_script(sid)


@app.put("/api/scripts/{sid}")
def save_script(sid: int, body: dict = Body(...), _: str = Depends(require_user)):
    r = db.q1("SELECT * FROM scripts WHERE id=?", (sid,))
    if not r:
        raise HTTPException(404, "không tìm thấy script")
    if r["is_seed"]:
        raise HTTPException(409, "bản gốc là read-only — hãy tạo một bản sao để sửa")
    source = body.get("source")
    if source is not None:
        _validate_script(source)
        db.ex("UPDATE scripts SET source=?, updated_at=? WHERE id=?",
              (source, time.time(), sid))
    if body.get("name"):
        db.ex("UPDATE scripts SET name=? WHERE id=?", (str(body["name"]), sid))
    return get_script(sid)


@app.delete("/api/scripts/{sid}")
def delete_script(sid: int, _: str = Depends(require_user)):
    r = db.q1("SELECT is_seed FROM scripts WHERE id=?", (sid,))
    if not r:
        raise HTTPException(404, "không tìm thấy script")
    if r["is_seed"]:
        raise HTTPException(409, "không thể xoá bản gốc")
    inuse = db.q1("SELECT name FROM jobs WHERE script_id=? AND status IN ('running','pending')",
                  (sid,))
    if inuse:
        raise HTTPException(409, f"script đang được job '{inuse['name']}' sử dụng")
    db.ex("DELETE FROM scripts WHERE id=?", (sid,))
    return {"ok": True}


def _validate_script(source):
    """Reject a script before it costs a GPU session.

    A syntax error or a missing CFG block only shows up minutes into a Kaggle run, after
    the queue wait and the torch reinstall, so both are checked here instead.
    """
    import ast
    if not isinstance(source, str) or not source.strip():
        raise HTTPException(400, "script rỗng")
    try:
        ast.parse(source)
    except SyntaxError as e:
        raise HTTPException(400, f"lỗi cú pháp dòng {e.lineno}: {e.msg}") from e
    # The orchestrator overwrites these three to wire the trainer to the files the
    # kernel prelude downloads, so a script that drops them cannot be scheduled.
    try:
        kernel_builder.rewrite_cfg(source, {"out_dir": "/tmp", "data_file": "x",
                                            "resume": "none"})
    except ValueError as e:
        raise HTTPException(400, f"{e} — khối CFG phải giữ đủ out_dir, data_file và resume")\
            from e


@app.post("/api/scripts/{sid}/preview")
def preview_kernel(sid: int, body: dict = Body(default={}), _: str = Depends(require_user)):
    """The exact file that would be pushed, with the token blanked out."""
    r = db.q1("SELECT * FROM scripts WHERE id=?", (sid,))
    if not r:
        raise HTTPException(404, "không tìm thấy script")
    try:
        src = kernel_builder.build(
            r["source"], hf_token="hf_" + "x" * 32,
            data_repo=str(body.get("data_repo") or "owner/dataset"),
            data_repo_type="dataset",
            bin_path=str(body.get("bin_path") or "train.bin"),
            idx_path=str(body.get("idx_path") or "train.idx"),
            ckpt_repo=str(body.get("ckpt_repo") or "owner/ckpt"),
            resume_from="ckpt_latest.pt", seq=2, job_id=0,
            account_label="account", kernel_ref="owner/slug",
            mirror_every_min=config.MIRROR_EVERY_MIN,
            heartbeat_min=config.HEARTBEAT_MIN,
            cfg_overrides=body.get("cfg_overrides") or {})
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return PlainTextResponse(src)


# --------------------------------------------------------------------------------------
# 2c. jobs
# --------------------------------------------------------------------------------------

def _job_public(r):
    d = dict(r)
    d["account_ids"] = json.loads(r["account_ids"])
    d["cfg_overrides"] = json.loads(r["cfg_overrides"] or "{}")
    # Which trainer, and which copy of it. The trainer key alone does not say what code a
    # session actually runs: a job pinned to a fork keeps running that fork long after the
    # seed row was re-seeded from engines/, so the script's name and origin belong on the
    # job — otherwise the only way to answer "what is this run training with" is the DB.
    d["trainer_label"] = config.TRAINERS.get(r["trainer"], {}).get("label", r["trainer"])
    sc = db.q1("SELECT name, is_seed FROM scripts WHERE id=?", (r["script_id"],))
    d["script_name"] = sc["name"] if sc else None
    d["script_is_seed"] = bool(sc["is_seed"]) if sc else None
    sess = db.q1("SELECT * FROM job_sessions WHERE job_id=? ORDER BY seq DESC LIMIT 1",
                 (r["id"],))
    d["current_session"] = dict(sess) if sess else None
    ck = db.q1("SELECT * FROM checkpoints WHERE job_id=? ORDER BY created_at DESC LIMIT 1",
               (r["id"],))
    d["checkpoint"] = dict(ck) if ck else None
    return d


def _job_or_404(jid):
    r = db.q1("SELECT * FROM jobs WHERE id=?", (jid,))
    if not r:
        raise HTTPException(404, "không tìm thấy job")
    return r


@app.get("/api/jobs")
def list_jobs(_: str = Depends(require_user)):
    return [_job_public(r) for r in db.q("SELECT * FROM jobs ORDER BY id DESC")]


@app.get("/api/jobs/{jid}")
def get_job(jid: int, _: str = Depends(require_user)):
    d = _job_public(_job_or_404(jid))
    d["sessions"] = db.rows_to_dicts(
        db.q("SELECT s.*, a.label AS account_label FROM job_sessions s "
             "LEFT JOIN kaggle_accounts a ON a.id=s.account_id "
             "WHERE s.job_id=? ORDER BY s.seq DESC", (jid,)))
    return d


@app.get("/api/jobs/{jid}/log")
def job_log(jid: int, limit: int = 200, level: str = None, source: str = None,
            since_id: int = 0, q: str = None, _: str = Depends(require_user)):
    """A job's own log, newest first.

    `since_id` lets the UI poll for what it has not seen instead of re-reading the last
    200 rows every twenty seconds; `level=error` is how you find the failure in a run that
    has logged forty thousand progress lines.
    """
    _job_or_404(jid)
    sql = "SELECT * FROM job_log WHERE job_id=?"
    args = [jid]
    if level:
        wanted = {"error": ("error",), "warn": ("warn", "error")}.get(level, (level,))
        sql += f" AND level IN ({','.join('?' * len(wanted))})"
        args += list(wanted)
    if source:
        sql += " AND source=?"
        args.append(source)
    if since_id:
        sql += " AND id > ?"
        args.append(since_id)
    if q:
        sql += " AND message LIKE ?"
        args.append(f"%{q}%")
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(max(1, min(int(limit), 2000)))
    return db.rows_to_dicts(db.q(sql, tuple(args)))


@app.get("/api/jobs/{jid}/session-log")
def job_session_log(jid: int, seq: int = 0, refresh: int = 0,
                    _: str = Depends(require_user)):
    """The live log of a session, as mirrored by the kernel itself.

    Kaggle answers a log request for a running kernel with 403, so this is the only way to
    watch a session that has not finished. `refresh=1` re-reads the relay repo now instead
    of showing what the last poll stored.
    """
    job = _job_or_404(jid)
    if seq:
        sess = db.q1("SELECT * FROM job_sessions WHERE job_id=? AND seq=?", (jid, seq))
    else:
        sess = db.q1("SELECT * FROM job_sessions WHERE job_id=? ORDER BY seq DESC LIMIT 1",
                     (jid,))
    if not sess:
        raise HTTPException(404, "job chưa có session nào")
    tail = sess["log_tail"]
    at = sess["log_tail_at"]
    progress = json.loads(sess["progress"]) if sess["progress"] else None
    if refresh:
        fresh = orchestrator.fetch_session_tail(dict(job))
        if fresh:
            tail, at = fresh, time.time()
            db.ex("UPDATE job_sessions SET log_tail=?, log_tail_at=? WHERE id=?",
                  (fresh[-100_000:], at, sess["id"]))
        progress = orchestrator.fetch_progress_json(dict(job)) or progress
    return {"seq": sess["seq"], "kernel_ref": sess["kernel_ref"], "status": sess["status"],
            "fetched_at": at, "progress": progress, "log": tail or "",
            "hint": "kernel tự đẩy log lên repo relay mỗi "
                    f"{config.HEARTBEAT_MIN} phút; Kaggle không cho đọc log khi kernel "
                    "đang chạy"}


@app.get("/api/jobs/{jid}/kernel-log")
def job_kernel_log(jid: int, seq: int = 0, tail: int = 400,
                   _: str = Depends(require_user)):
    """The raw Kaggle log of one session, straight from the API.

    Only useful once the session has ended — Kaggle returns 403 for a running kernel, and
    that 403 is passed on as an explanation rather than hidden, because "empty log" and
    "not allowed to read it yet" are different problems.
    """
    _job_or_404(jid)
    if seq:
        sess = db.q1("SELECT * FROM job_sessions WHERE job_id=? AND seq=?", (jid, seq))
    else:
        sess = db.q1("SELECT * FROM job_sessions WHERE job_id=? ORDER BY seq DESC LIMIT 1",
                     (jid,))
    if not sess:
        raise HTTPException(404, "job chưa có session nào")
    acct = db.q1("SELECT * FROM kaggle_accounts WHERE id=?", (sess["account_id"],))
    if not acct:
        raise HTTPException(409, "tài khoản của session đã bị xoá")
    owner, slug = sess["kernel_ref"].split("/", 1)
    try:
        text = orchestrator.account_client(acct).kernel_log(owner, slug, tail=tail)
    except KaggleError as e:
        raise HTTPException(502, f"Kaggle không trả log ({e}) — kernel đang chạy thì "
                                 "endpoint này luôn 403, hãy dùng /session-log")from e
    return PlainTextResponse(text or "(log rỗng)")


@app.post("/api/jobs")
def create_job(body: dict = Body(...), _: str = Depends(require_user)):
    trainer = str(body.get("trainer") or "")
    if trainer not in config.TRAINERS:
        raise HTTPException(400, f"trainer không hợp lệ: {trainer}")
    for field, table, msg in (("script_id", "scripts", "script"),
                              ("datasource_id", "datasources", "dataset"),
                              ("hf_token_id", "hf_tokens", "Hugging Face token")):
        val = body.get(field)
        if not val or not db.q1(f"SELECT id FROM {table} WHERE id=?", (val,)):
            raise HTTPException(400, f"thiếu hoặc sai {msg}")
    account_ids = body.get("account_ids") or []
    if not isinstance(account_ids, list) or not account_ids:
        raise HTTPException(400, "chọn ít nhất một tài khoản Kaggle")
    for aid in account_ids:
        if not db.q1("SELECT id FROM kaggle_accounts WHERE id=?", (aid,)):
            raise HTTPException(400, f"tài khoản {aid} không tồn tại")
    ckpt_repo = str(body.get("ckpt_repo") or "").strip()
    if "/" not in ckpt_repo:
        raise HTTPException(400, "ckpt_repo phải có dạng owner/name")

    script = db.q1("SELECT trainer FROM scripts WHERE id=?", (body["script_id"],))
    if script["trainer"] != trainer:
        raise HTTPException(400, "script thuộc về một trainer khác")

    cfg = body.get("cfg_overrides") or {}
    if not isinstance(cfg, dict):
        raise HTTPException(400, "cfg_overrides phải là một object")
    # Fail here rather than at push time, when a session slot is already committed.
    try:
        kernel_builder.rewrite_cfg(
            db.q1("SELECT source FROM scripts WHERE id=?", (body["script_id"],))["source"],
            {**cfg, "out_dir": "/tmp", "data_file": "x", "resume": "none"})
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    now = time.time()
    # A job can take over a run that was driven by hand: whoever moved the checkpoint into
    # the relay repo knows the step and token count it stands at, and passing them here is
    # what makes the progress and the token budget read correctly from the first tick
    # instead of after the first session reports. The kernel resumes from the relay either
    # way — these two numbers are bookkeeping, not instructions to the trainer.
    adopt_step = body.get("last_step")
    adopt_tokens = body.get("last_tokens")
    jid = db.ex(
        "INSERT INTO jobs(name, trainer, script_id, datasource_id, hf_token_id, ckpt_repo, "
        "account_ids, cfg_overrides, status, max_sessions, mirror_every_min, "
        "last_step, last_tokens, created_at, updated_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (str(body.get("name") or f"{trainer} run"), trainer, body["script_id"],
         body["datasource_id"], body["hf_token_id"], ckpt_repo, json.dumps(account_ids),
         json.dumps(cfg), "pending", int(body.get("max_sessions") or 0),
         int(body.get("mirror_every_min") or 0),
         int(adopt_step) if adopt_step else None,
         int(adopt_tokens) if adopt_tokens else None, now, now))
    db.log_job(jid, f"job created — {trainer}, {len(account_ids)} account(s), "
                    f"relay {ckpt_repo}", source="api")
    db.log_job(jid, f"cfg overrides: {json.dumps(cfg, sort_keys=True)}", source="api")
    if adopt_tokens or adopt_step:
        db.log_job(jid, f"adopting an existing run: step={adopt_step} tokens={adopt_tokens} "
                        f"— the next session resumes from {ckpt_repo}/ckpt_latest.pt",
                   source="api")
    log.info("job %s created: %s", jid, json.dumps({
        "trainer": trainer, "ckpt_repo": ckpt_repo, "accounts": account_ids,
        "cfg": cfg, "adopt": [adopt_step, adopt_tokens]}, default=str))
    return _job_public(_job_or_404(jid))


@app.post("/api/jobs/{jid}/start")
def start_job(jid: int, _: str = Depends(require_user)):
    r = _job_or_404(jid)
    if r["status"] == "running":
        raise HTTPException(409, "job đang chạy")
    db.ex("UPDATE jobs SET status='running', last_error=NULL, updated_at=? WHERE id=?",
          (time.time(), jid))
    db.log_job(jid, "job started")
    orchestrator.kick()
    return _job_public(_job_or_404(jid))


@app.post("/api/jobs/{jid}/pause")
def pause_job(jid: int, _: str = Depends(require_user)):
    """Stop launching new sessions. Anything already on Kaggle keeps running."""
    _job_or_404(jid)
    db.ex("UPDATE jobs SET status='paused', updated_at=? WHERE id=?", (time.time(), jid))
    db.log_job(jid, "job paused — the session in flight is left to finish")
    return _job_public(_job_or_404(jid))


@app.post("/api/jobs/{jid}/tick")
def tick_job_now(jid: int, _: str = Depends(require_user)):
    """Poll and, if the slot is free, launch — without waiting for the next period."""
    job = _job_or_404(jid)
    if job["status"] != "running":
        raise HTTPException(409, "job không ở trạng thái running")
    if not orchestrator.tick_job(dict(job), blocking=False):
        raise HTTPException(409, "job đang được kiểm tra, thử lại sau vài giây")
    return get_job(jid)


@app.post("/api/jobs/{jid}/download-checkpoint")
def job_download_ckpt(jid: int, _: str = Depends(require_user)):
    job = _job_or_404(jid)
    try:
        path = orchestrator.download_checkpoint(dict(job), "(manual)")
    except Exception as e:                                        # noqa: BLE001
        raise HTTPException(502, str(e)) from e
    if not path:
        raise HTTPException(404, "chưa có checkpoint nào trong repo relay")
    return db.rows_to_dicts(db.q(
        "SELECT * FROM checkpoints WHERE job_id=? ORDER BY created_at DESC LIMIT 1", (jid,)))[0]


@app.get("/api/jobs/{jid}/progress")
def job_progress(jid: int, _: str = Depends(require_user)):
    job = _job_or_404(jid)
    return {"remote": orchestrator.fetch_progress_json(dict(job)),
            "job": _job_public(job)}


@app.delete("/api/jobs/{jid}")
def delete_job(jid: int, _: str = Depends(require_user)):
    job = _job_or_404(jid)
    if job["status"] == "running":
        raise HTTPException(409, "hãy pause job trước khi xoá")
    for ck in db.q("SELECT path FROM checkpoints WHERE job_id=?", (jid,)):
        if os.path.exists(ck["path"]):
            os.remove(ck["path"])
    db.ex("DELETE FROM jobs WHERE id=?", (jid,))
    return {"ok": True}


@app.get("/api/checkpoints")
def list_checkpoints(_: str = Depends(require_user)):
    return db.rows_to_dicts(db.q(
        "SELECT c.*, j.name AS job_name FROM checkpoints c "
        "LEFT JOIN jobs j ON j.id=c.job_id ORDER BY c.created_at DESC"))


# --------------------------------------------------------------------------------------
# 3. inference
# --------------------------------------------------------------------------------------

_infer_lock = threading.Lock()


@app.get("/api/infer/state")
def infer_state(_: str = Depends(require_user)):
    return {
        "loaded": inference.loaded_meta(),
        "checkpoints": db.rows_to_dicts(db.q(
            "SELECT c.*, j.name AS job_name FROM checkpoints c "
            "LEFT JOIN jobs j ON j.id=c.job_id ORDER BY c.created_at DESC")),
        "sample_prompts": config.SAMPLE_PROMPTS,
    }


@app.post("/api/infer/load")
def infer_load(body: dict = Body(...), _: str = Depends(require_user)):
    ckpt_id = body.get("checkpoint_id")
    if ckpt_id:
        row = db.q1("SELECT * FROM checkpoints WHERE id=?", (ckpt_id,))
        if not row:
            raise HTTPException(404, "không tìm thấy checkpoint")
        path, trainer = row["path"], row["trainer"]
    else:
        path = str(body.get("path") or "")
        trainer = str(body.get("trainer") or "")
        if trainer not in config.TRAINERS:
            raise HTTPException(400, "thiếu trainer")
        if not os.path.abspath(path).startswith(os.path.abspath(config.DATA_DIR)):
            raise HTTPException(400, "chỉ nạp được checkpoint nằm trong thư mục data/")
    if not os.path.exists(path):
        raise HTTPException(404, f"không có file {path}")
    with _infer_lock:
        try:
            return inference.load(trainer, path, bitnet=body.get("bitnet"), device="cpu")
        except Exception as e:                                    # noqa: BLE001
            raise HTTPException(500, f"nạp model thất bại: {e}") from e


@app.post("/api/infer/unload")
def infer_unload(_: str = Depends(require_user)):
    inference.unload()
    return {"ok": True}


@app.post("/api/infer/run")
def infer_run(body: dict = Body(...), _: str = Depends(require_user)):
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(400, "thiếu prompt")
    if not inference.loaded_meta():
        raise HTTPException(409, "chưa nạp model")
    with _infer_lock:
        try:
            out = inference.generate(
                prompt,
                max_tokens=int(body.get("max_tokens") or 200),
                temperature=float(body.get("temperature", 1.0)),
                top_p=float(body.get("top_p", 0.9)),
                raw=bool(body.get("raw")),
            )
        except Exception as e:                                    # noqa: BLE001
            raise HTTPException(500, str(e)) from e
    out["model"] = inference.loaded_meta()
    return out


@app.post("/api/infer/bench")
def infer_bench(body: dict = Body(...), _: str = Depends(require_user)):
    """Run several prompts and report the aggregate decode rate."""
    prompts = body.get("prompts") or config.SAMPLE_PROMPTS[:3]
    if not inference.loaded_meta():
        raise HTTPException(409, "chưa nạp model")
    runs, tokens, seconds = [], 0, 0.0
    with _infer_lock:
        for p in prompts:
            r = inference.generate(
                str(p), max_tokens=int(body.get("max_tokens") or 64),
                temperature=float(body.get("temperature", 0.0)),
                top_p=float(body.get("top_p", 1.0)))
            runs.append(r)
            tokens += r["generated_tokens"]
            seconds += r["decode_sec"]
    return {
        "runs": runs,
        "total_generated": tokens,
        "total_decode_sec": round(seconds, 3),
        "avg_decode_tok_s": round(tokens / seconds, 2) if seconds > 0 else None,
        "model": inference.loaded_meta(),
    }


# --------------------------------------------------------------------------------------
# static
# --------------------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.exception_handler(StarletteHTTPException)
def _spa_fallback(request, exc):
    """Serve index.html for unknown non-API paths, but never for /api/*.

    Without the second half every API 404 came back as the SPA's own "not found",
    replacing the handler's real message ("không tìm thấy job") with a useless one.
    """
    if exc.status_code != 404 or request.url.path.startswith("/api/"):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code,
                            headers=getattr(exc, "headers", None))
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def revalidate_ui(request, call_next):
    """Send the UI shell and its assets with no-cache so a deploy is never missed.

    StaticFiles answers with an ETag and Last-Modified but no Cache-Control, which lets a
    browser keep app.js for the heuristic lifetime of its Last-Modified date. app.js had
    sat unchanged for weeks when the export buttons shipped, so the browser was entitled
    to run the old script against the freshly deployed index.html: the buttons rendered
    but their handlers did not exist until a hard refresh. no-cache still permits a cached
    copy, it just has to revalidate (a cheap 304) before use.
    """
    resp = await call_next(request)
    if request.url.path.startswith("/static/") or \
            resp.headers.get("content-type", "").startswith("text/html"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
