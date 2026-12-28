"""Paths, constants and the login credentials read from server.md.

The credentials live in server.md rather than in this file because that is where the
operator already keeps them; parsing them means there is exactly one place to change a
password, and no copy of it inside the source tree.
"""
import os
import re
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINES_DIR = os.path.join(ROOT, "engines")
DATA_DIR = os.environ.get("SOW_DATA_DIR", os.path.join(ROOT, "data"))
DB_PATH = os.path.join(DATA_DIR, "sow.db")
CKPT_DIR = os.path.join(DATA_DIR, "checkpoints")
KEY_PATH = os.path.join(DATA_DIR, "secret.key")
# Overridable so tests never have to write into a real checkout. The smoke test used to
# create server.md at the repo root and delete it afterwards, which silently destroyed
# the operator's actual credentials file.
SERVER_MD = os.environ.get("SOW_SERVER_MD") or os.path.join(ROOT, "server.md")

KAGGLE_BASE = "https://www.kaggle.com/api/v1"
HF_BASE = "https://huggingface.co"

# How long a browser session stays valid.
SESSION_TTL_SEC = 12 * 3600

# Set SOW_SECURE_COOKIE=1 wherever the app is behind TLS, so the session cookie is never
# sent over plain HTTP. It is off by default because a local run on http://127.0.0.1
# would otherwise never keep a session — the browser would drop the cookie on arrival.
SECURE_COOKIE = os.environ.get("SOW_SECURE_COOKIE", "").strip() in ("1", "true", "yes")

# The orchestrator's poll period. The spec asks for 10 minutes; it is a setting rather
# than a literal so a run can be watched more closely while it is being debugged.
POLL_INTERVAL_SEC = int(os.environ.get("SOW_POLL_INTERVAL", 600))

# Kaggle gives a GPU session at most 12h of wall clock and kills it without warning.
# The trainer self-exits at time_budget_min, so keep that under the ceiling.
KAGGLE_SESSION_MAX_MIN = 690

# A session is worth starting once the account has this much GPU quota left. An account
# with more than a whole session's worth is always preferred; below that the session is
# shortened to fit what the account has (see orchestrator.session_budget_min), so half an
# hour — the prelude plus ten minutes of training that ends with a checkpoint — is worth
# starting, and five accounts each holding a part-used quota are not left idle until the
# weekly reset. What this floor must never allow is a session too short to get past the
# prelude, which would spend the quota and relay nothing.
MIN_GPU_HOURS_TO_START = float(os.environ.get("SOW_MIN_GPU_HOURS", 0.5))

# What the prelude costs before step 1: pip, a 4 GB data download, a torch reinstall and a
# CUDA compile, all of it on the GPU clock. Measured at 10-20 min. It is reserved out of
# an account's quota, so the trainer's own time budget is what is left after it.
SESSION_SETUP_MIN = int(os.environ.get("SOW_SETUP_MIN", 20))

# How often the kernel mirrors its 2.3 GB checkpoint to the relay repo. The trainer saves
# every ckpt_every_min (30 by default) and a mirror only uploads when the file changed, so
# a smaller number here cannot mirror more often than the trainer writes. This bounds what
# an unannounced Kaggle kill costs: at most this many minutes of training.
MIRROR_EVERY_MIN = int(os.environ.get("SOW_MIRROR_EVERY_MIN", 30))

# How often the kernel pushes progress.json + the tail of its own log. Small files, so
# this can be frequent — it is the only live view into a running session, since Kaggle
# refuses to serve the log of a kernel that has not finished.
HEARTBEAT_MIN = int(os.environ.get("SOW_HEARTBEAT_MIN", 5))

# A running session that has not pushed a heartbeat for this long is reported as stalled.
# Two heartbeat periods plus room for one slow 2.3 GB mirror to hold the lock.
STALL_AFTER_MIN = int(os.environ.get("SOW_STALL_AFTER_MIN", 25))

# Kaggle has no "list my running sessions" call, so the account screen polls kernels/status
# for each of the notebooks it scans. Done one at a time that is 40-100 seconds per account
# — long enough that the panel looks broken rather than slow. The calls are independent, so
# they run on this many threads at once. Kept modest: two accounts load at a time in the UI,
# so this is half of what Kaggle sees in flight from one browser.
SESSION_SCAN_WORKERS = int(os.environ.get("SOW_SESSION_SCAN_WORKERS", 6))

# And a status call that has not come back in this long is dropped rather than waited out.
# The client's default (120s, sized for a checkpoint upload) meant one notebook Kaggle
# would not answer for could hold a panel for two minutes — twelve of them, serially, for
# most of half an hour. A dropped status reads as "không đọc được trạng thái" in the panel
# and costs nothing else: what the server knows it launched is reported either way.
SESSION_SCAN_TIMEOUT_S = int(os.environ.get("SOW_SESSION_SCAN_TIMEOUT_S", 20))

# How close to exit_tokens counts as having reached it. The token count the server reads
# off a step line is rounded down to 0.1M and only printed every 20 steps, so a run that
# stops precisely on its budget still reports a number below it; without a margin the job
# is never finished and the orchestrator keeps launching sessions after the run is over.
# The margin costs at most this fraction of the token budget.
EXIT_TOKENS_SLACK = float(os.environ.get("SOW_EXIT_TOKENS_SLACK", 0.001))

# How many sessions may finish in a row without the run advancing a single step before the
# job is stopped. Each one costs an account 10+ minutes of quota and a 2.3 GB download to
# hand back the checkpoint it was given, so the count is small; three leaves room for a
# couple of transient failures (a queue, a dropped download) before a person has to look.
IDLE_SESSIONS_BEFORE_STOP = int(os.environ.get("SOW_IDLE_SESSIONS_STOP", 3))

# The three trainers of the son-of-wall repo. `module` is the directory under engines/,
# `train` the file inside it, `infer_class` the RNN class its inference module exposes.
TRAINERS = {
    "sow-match": {
        "label": "sow-match — dense fp32",
        "dir": "sow_match",
        "train": "sow_match_train.py",
        "infer": "sow_match_infer",
        "infer_class": "SowMatchRNN",
        "packed_io": "sow_match_packed_io",
        "bitnet": False,
        "desc": "Baseline dense fp32 backbone (nn.Linear). Largest checkpoint, reference quality.",
    },
    "sow-ternary": {
        "label": "sow-ternary — BitNet b1.58",
        "dir": "sow_ternary",
        "train": "sow_ternary_train.py",
        "infer": "sow_ternary_infer",
        "infer_class": "SowTernaryRNN",
        "packed_io": "sow_ternary_packed_io",
        "bitnet": True,
        "desc": "Ternary {-1,0,+1} weights + int8 activations, QAT with a straight-through estimator.",
    },
    "sow-deepembed": {
        "label": "sow-deep-embed-ternary — ternary + DeepEmbed",
        "dir": "sow_deepembed",
        "train": "sow_deepembed_train.py",
        "infer": "sow_deepembed_infer",
        "infer_class": "SowDeepEmbedRNN",
        "packed_io": "sow_deepembed_packed_io",
        "bitnet": True,
        "desc": "sow-ternary plus a per-token DeepEmbed table multiplied into the ffn hidden state.",
    },
}

SAMPLE_PROMPTS = [
    "123 + 456 = ?",
    "789 - 321 = ?",
    "What is the capital of France?",
    "Write a short poem about the sea.",
    "Solve: 17 * 23 = ?",
    "Explain in one sentence what a recurrent neural network is.",
    "-450 + 620 = ?",
    "Translate to Vietnamese: good morning",
]


def git_revision():
    """The commit this checkout is running, short form, or "unknown".

    The deploy workflow polls /api/health until it sees the sha it just pushed, which is
    how a deploy proves the new code is actually serving rather than that ssh exited 0.
    """
    head = os.path.join(ROOT, ".git", "HEAD")
    try:
        with open(head, encoding="utf-8") as f:
            ref = f.read().strip()
        if ref.startswith("ref: "):
            path = os.path.join(ROOT, ".git", ref[5:])
            if not os.path.exists(path):
                # A packed ref: the loose file is gone, so read packed-refs instead.
                name = ref[5:]
                with open(os.path.join(ROOT, ".git", "packed-refs"), encoding="utf-8") as f:
                    for line in f:
                        if line.rstrip().endswith(" " + name):
                            return line.split()[0][:12]
                return "unknown"
            with open(path, encoding="utf-8") as f:
                return f.read().strip()[:12]
        return ref[:12]
    except OSError:
        return "unknown"


def read_login_credentials():
    """Pull the `username:` / `password:` pair off the top of server.md.

    Only the first pair is taken: the file also lists per-host root logins further down,
    and those must never become web logins.
    """
    user = passwd = None
    try:
        with open(SERVER_MD, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\s*username\s*:\s*(\S+)", line, re.I)
                if m and user is None:
                    user = m.group(1)
                    continue
                m = re.match(r"\s*password\s*:\s*(\S+)", line, re.I)
                if m and user is not None and passwd is None:
                    passwd = m.group(1)
                    break
    except FileNotFoundError:
        pass
    if not user or not passwd:
        raise SystemExit(
            f"{SERVER_MD}: expected a 'username:' line followed by a 'password:' line")
    return user, passwd


def write_login_password(new_password: str):
    """Replace the web login password in server.md, leaving everything else intact.

    Only the value on the first `password:` line that follows the first `username:` line
    is touched: the per-host `account:`/`pass:` logins further down are a different kind of
    credential and must survive verbatim. The write goes through a temp file and os.replace
    so a crash cannot leave a half-written credentials file, and it targets the resolved
    path so a symlinked server.md (the deploy keeps it at /var/lib/sow/server.md) is not
    replaced by a regular file.
    """
    with open(SERVER_MD, encoding="utf-8") as f:
        lines = f.readlines()
    seen_user = False
    for i, line in enumerate(lines):
        if re.match(r"\s*username\s*:", line, re.I):
            seen_user = True
            continue
        if seen_user and re.match(r"\s*password\s*:", line, re.I):
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = f"{indent}password: {new_password}\n"
            break
    else:
        raise ValueError(f"{SERVER_MD}: no 'username:'/'password:' pair to update")

    real = os.path.realpath(SERVER_MD)
    mode = os.stat(real).st_mode
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(real), prefix=".server.md.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(lines)
        os.chmod(tmp, mode & 0o777)
        os.replace(tmp, real)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
