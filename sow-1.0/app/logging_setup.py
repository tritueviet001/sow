"""One place that decides where a log line goes.

A training run here is unattended for eight hours at a time and spans three machines
(this server, Kaggle, the Hugging Face relay), so the only way to answer "what is it
doing / where did it break" is for every hop to leave a line behind. Three sinks:

  stdout           picked up by systemd, so `journalctl -u sow -f` still works
  data/logs/sow.log rotating file, survives a restart and a deploy — the checkout is
                   replaced by every deploy, the data directory is not
  job_log table    the per-job story shown in the UI (written by db.log_job)

The file is under SOW_DATA_DIR rather than in the checkout for exactly that reason: a
deploy does `git checkout --force`, and a log that a deploy can wipe is no use for
working out what happened before the deploy.

Access logs are filtered: the browser polls /api/jobs every 20 seconds, and 4,300
successful polls a day would bury the one line that matters. Anything that is not a
plain 2xx on a polling endpoint is kept.
"""
import logging
import logging.handlers
import os
import re

from . import config

LOG_DIR = os.path.join(config.DATA_DIR, "logs")
LOG_PATH = os.path.join(LOG_DIR, "sow.log")
MAX_BYTES = 8 * 1024 * 1024
BACKUPS = 5

FORMAT = "%(asctime)s %(levelname)-7s %(name)-22s %(threadName)-18s %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"

# Polling endpoints whose successful requests are not worth a line each.
_QUIET = re.compile(r'"(GET|POST) (/api/jobs|/api/health|/api/me|/api/logs|/static/)')

_configured = False


class _QuietAccess(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        if _QUIET.search(msg) and re.search(r'" 2\d\d ', msg + " "):
            return False
        return True


def setup():
    """Idempotent: uvicorn imports the app module more than once under --reload."""
    global _configured
    if _configured:
        return LOG_PATH
    os.makedirs(LOG_DIR, exist_ok=True)
    level = getattr(logging, os.environ.get("SOW_LOG_LEVEL", "INFO").upper(), logging.INFO)

    fmt = logging.Formatter(FORMAT, DATEFMT)
    file_h = logging.handlers.RotatingFileHandler(
        LOG_PATH, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
    file_h.setFormatter(fmt)
    file_h.setLevel(level)

    root = logging.getLogger()
    root.setLevel(level)
    # uvicorn installs its own stdout handlers; adding one more would double every line
    # in the journal. The file handler is the only sink added here.
    if not any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
        root.addHandler(file_h)
    if not root.handlers or all(isinstance(h, logging.handlers.RotatingFileHandler)
                               for h in root.handlers):
        stream = logging.StreamHandler()
        stream.setFormatter(fmt)
        root.addHandler(stream)

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.propagate = True                      # so the file gets them too
    logging.getLogger("uvicorn.access").addFilter(_QuietAccess())

    _configured = True
    logging.getLogger("sow").info("logging to %s (level %s, %d MB x %d)",
                                  LOG_PATH, logging.getLevelName(level),
                                  MAX_BYTES // (1024 * 1024), BACKUPS)
    return LOG_PATH


def get(name):
    return logging.getLogger(f"sow.{name}")


def tail(limit=400, level=None, needle=None):
    """The last `limit` lines of the log file, newest last.

    Reads the tail of the current file plus, if needed, the previous rotation, so a
    rotation a minute ago does not make the UI look like the app just started. Filtering
    happens on the text because the file is the only record — there is no log table.
    """
    limit = max(1, min(int(limit), 5000))
    want = None
    if level:
        order = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        lv = level.upper()
        if lv in order:
            want = set(order[order.index(lv):])
    lines = []
    for path in (LOG_PATH + ".1", LOG_PATH):
        if not os.path.exists(path):
            continue
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                # 2 KB per wanted line is plenty for this format and bounds the read.
                f.seek(max(0, size - limit * 2048))
                chunk = f.read().decode("utf-8", "replace")
            if size > limit * 2048:
                chunk = chunk.split("\n", 1)[-1]      # drop the half line at the front
            lines.extend(chunk.splitlines())
        except OSError:
            continue
    if want:
        lines = [ln for ln in lines if any(f" {w} " in ln[:60] for w in want)]
    if needle:
        low = needle.lower()
        lines = [ln for ln in lines if low in ln.lower()]
    return lines[-limit:]
