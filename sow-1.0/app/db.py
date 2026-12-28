"""SQLite storage.

One file, one connection per thread. The orchestrator runs on a background thread and
the request handlers on the server's own threads, so `check_same_thread=False` plus WAL
is the arrangement that lets both write without stepping on each other.
"""
import logging
import os
import sqlite3
import threading
import time

from . import config

_local = threading.local()
_init_lock = threading.Lock()
_initialised = False

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    token       TEXT PRIMARY KEY,
    username    TEXT NOT NULL,
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS kaggle_accounts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    label        TEXT NOT NULL,
    username     TEXT,                       -- resolved from the API, may be NULL until first sync
    token_enc    TEXT NOT NULL,
    enabled      INTEGER NOT NULL DEFAULT 1,
    gpu_used_s   REAL,
    gpu_total_s  REAL,
    quota_reset  TEXT,
    last_sync    REAL,
    last_error   TEXT,
    created_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS hf_tokens (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT NOT NULL,
    token_enc   TEXT NOT NULL,
    hf_user     TEXT,
    last_error  TEXT,
    created_at  REAL NOT NULL
);

-- A .bin/.idx pair (or a lone .bin) living in a Hugging Face dataset repo.
CREATE TABLE IF NOT EXISTS datasources (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT NOT NULL,
    hf_token_id INTEGER REFERENCES hf_tokens(id) ON DELETE SET NULL,
    repo_id     TEXT NOT NULL,
    repo_type   TEXT NOT NULL DEFAULT 'dataset',
    bin_path    TEXT NOT NULL,
    idx_path    TEXT,
    created_at  REAL NOT NULL
);

-- An editable copy of one of the three trainers. Seeded from engines/ on first boot.
CREATE TABLE IF NOT EXISTS scripts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trainer     TEXT NOT NULL,
    name        TEXT NOT NULL,
    source      TEXT NOT NULL,
    is_seed     INTEGER NOT NULL DEFAULT 0,
    updated_at  REAL NOT NULL,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL,
    trainer        TEXT NOT NULL,
    script_id      INTEGER REFERENCES scripts(id),
    datasource_id  INTEGER REFERENCES datasources(id),
    hf_token_id    INTEGER REFERENCES hf_tokens(id),
    ckpt_repo      TEXT NOT NULL,          -- HF repo that relays ckpt_latest.pt between sessions
    account_ids    TEXT NOT NULL,          -- JSON list, tried in this order
    cfg_overrides  TEXT NOT NULL DEFAULT '{}',
    status         TEXT NOT NULL,          -- pending|running|paused|done|error|stopped
    total_sessions INTEGER NOT NULL DEFAULT 0,
    max_sessions   INTEGER NOT NULL DEFAULT 0,   -- 0 = until the token budget is reached
    last_step      INTEGER,
    last_tokens    INTEGER,
    last_loss      REAL,
    last_error     TEXT,
    -- How often the kernel mirrors its (2.3 GB) checkpoint to the relay. 0 = fall back
    -- to the server default. Independent of the heartbeat, which is small and frequent.
    mirror_every_min INTEGER NOT NULL DEFAULT 0,
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL
);

-- One Kaggle kernel run of a job.
CREATE TABLE IF NOT EXISTS job_sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id       INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    account_id   INTEGER NOT NULL REFERENCES kaggle_accounts(id),
    kernel_ref   TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    status       TEXT NOT NULL,           -- pushed|queued|running|complete|error|cancelled
    step         INTEGER,
    tokens       INTEGER,
    loss         REAL,
    started_at   REAL NOT NULL,
    finished_at  REAL,
    last_poll    REAL,
    message      TEXT,
    -- Kaggle refuses the log of a running kernel, so the kernel mirrors its own stdout
    -- to the relay repo and the poller parks the newest copy here. This is the only way
    -- to see inside a session that is still in flight.
    log_tail     TEXT,
    log_tail_at  REAL,
    progress     TEXT,                    -- the relay's progress.json, verbatim
    kt_s         REAL,
    elapsed_min  REAL
);

CREATE TABLE IF NOT EXISTS job_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id     INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    ts         REAL NOT NULL,
    level      TEXT NOT NULL,
    message    TEXT NOT NULL,
    source     TEXT                      -- which stage wrote it: tick|kaggle|hf|ckpt|api
);

CREATE INDEX IF NOT EXISTS idx_job_log_job ON job_log(job_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_job_sessions_job ON job_sessions(job_id, seq DESC);

-- Checkpoints the server has pulled down. Only the newest per job is kept on disk.
CREATE TABLE IF NOT EXISTS checkpoints (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      INTEGER REFERENCES jobs(id) ON DELETE CASCADE,
    session_id  INTEGER REFERENCES job_sessions(id) ON DELETE SET NULL,
    trainer     TEXT NOT NULL,
    path        TEXT NOT NULL,
    step        INTEGER,
    tokens      INTEGER,
    size_bytes  INTEGER,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def connect():
    conn = getattr(_local, "conn", None)
    if conn is None:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        conn = sqlite3.connect(config.DB_PATH, check_same_thread=False, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        _local.conn = conn
    return conn


# Columns added after the first release. CREATE TABLE IF NOT EXISTS does nothing to a
# table that already exists, so a deploy onto a live database has to add them by hand —
# dropping and recreating would take the Kaggle tokens, the jobs and their history with
# it. Every entry here must be nullable or carry a default, since existing rows get it.
MIGRATIONS = [
    ("job_log", "source", "TEXT"),
    ("job_sessions", "log_tail", "TEXT"),
    ("job_sessions", "log_tail_at", "REAL"),
    ("job_sessions", "progress", "TEXT"),
    ("job_sessions", "kt_s", "REAL"),
    ("job_sessions", "elapsed_min", "REAL"),
    ("jobs", "mirror_every_min", "INTEGER NOT NULL DEFAULT 0"),
]


def migrate():
    """Add any column MIGRATIONS lists that the live database is missing.

    Returns the list of columns it added, so startup can say so in the log — a silent
    migration is indistinguishable from a migration that did not run.
    """
    conn = connect()
    added = []
    for table, column, decl in MIGRATIONS:
        have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if not have:
            continue                      # the table itself is new; SCHEMA just made it
        if column in have:
            continue
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        added.append(f"{table}.{column}")
    conn.commit()
    return added


def init():
    global _initialised
    with _init_lock:
        if _initialised:
            return
        os.makedirs(config.DATA_DIR, exist_ok=True)
        os.makedirs(config.CKPT_DIR, exist_ok=True)
        connect().executescript(SCHEMA)
        connect().commit()
        added = migrate()
        if added:
            logging.getLogger("sow.db").info("migrated: added %s", ", ".join(added))
        _initialised = True


def q(sql, args=()):
    return connect().execute(sql, args).fetchall()


def q1(sql, args=()):
    return connect().execute(sql, args).fetchone()


def ex(sql, args=()):
    conn = connect()
    cur = conn.execute(sql, args)
    conn.commit()
    return cur.lastrowid


def rows_to_dicts(rows):
    return [dict(r) for r in rows]


def get_setting(key, default=None):
    r = q1("SELECT value FROM settings WHERE key=?", (key,))
    return r["value"] if r else default


def set_setting(key, value):
    ex("INSERT INTO settings(key, value) VALUES(?,?) "
       "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))


_LOG_LEVELS = {"info": logging.INFO, "warn": logging.WARNING, "error": logging.ERROR,
               "debug": logging.DEBUG}


def log_job(job_id, message, level="info", source=None):
    """One line in a job's story: to the database for the UI, to the file log for grep.

    Both sinks, always. The database row is what the operator sees next to the job; the
    file line is what survives a database that is locked, a job that has been deleted, or
    a question asked from a terminal rather than a browser.
    """
    logging.getLogger("sow.job").log(_LOG_LEVELS.get(level, logging.INFO),
                                     "job=%s %s%s", job_id,
                                     f"[{source}] " if source else "", message)
    try:
        ex("INSERT INTO job_log(job_id, ts, level, message, source) VALUES(?,?,?,?,?)",
           (job_id, time.time(), level, message, source))
    except sqlite3.Error as e:
        # Never let logging be the thing that kills a tick.
        logging.getLogger("sow.job").error("could not write job_log row: %s", e)


def prune_job_log(job_id, keep=4000):
    """Cap one job's log. A 13-session run at a poll a minute writes tens of thousands
    of rows, and the UI only ever reads the newest few hundred."""
    ex("DELETE FROM job_log WHERE job_id=? AND id NOT IN "
       "(SELECT id FROM job_log WHERE job_id=? ORDER BY id DESC LIMIT ?)",
       (job_id, job_id, keep))
