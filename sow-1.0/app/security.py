"""Login sessions and at-rest encryption for the Kaggle / Hugging Face tokens.

The tokens are live credentials with write access to someone's account, so they are not
stored in the clear. The key sits in data/secret.key at mode 0600 — that protects a
leaked database file (a backup, a copied volume), not an attacker who is already root
on the box. There is no secret-store on these hosts to do better.
"""
import base64
import hashlib
import hmac
import os
import secrets
import time

from . import config, db

_key_cache = None


def _key():
    global _key_cache
    if _key_cache is None:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        if not os.path.exists(config.KEY_PATH):
            fd = os.open(config.KEY_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
        with open(config.KEY_PATH, "rb") as f:
            _key_cache = f.read()
    return _key_cache


def _keystream(nonce, n):
    """Counter-mode stream from SHA-256. Enough for short secrets, no third-party dep."""
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(_key() + nonce + counter.to_bytes(8, "big")).digest()
        counter += 1
    return bytes(out[:n])


def encrypt(plaintext: str) -> str:
    raw = plaintext.encode()
    nonce = secrets.token_bytes(16)
    ct = bytes(a ^ b for a, b in zip(raw, _keystream(nonce, len(raw))))
    tag = hmac.new(_key(), nonce + ct, hashlib.sha256).digest()[:16]
    return base64.urlsafe_b64encode(nonce + tag + ct).decode()


def decrypt(blob: str) -> str:
    data = base64.urlsafe_b64decode(blob.encode())
    nonce, tag, ct = data[:16], data[16:32], data[32:]
    if not hmac.compare_digest(tag, hmac.new(_key(), nonce + ct, hashlib.sha256).digest()[:16]):
        raise ValueError("stored token failed its integrity check (wrong data/secret.key?)")
    return bytes(a ^ b for a, b in zip(ct, _keystream(nonce, len(ct)))).decode()


def mask(token: str) -> str:
    """What the UI shows instead of the token itself."""
    if len(token) <= 10:
        return "*" * len(token)
    return f"{token[:6]}...{token[-4:]}"


def check_login(username: str, password: str) -> bool:
    want_u, want_p = config.read_login_credentials()
    # Compare both halves unconditionally so a wrong username and a wrong password take
    # the same time.
    ok_u = hmac.compare_digest(username.encode(), want_u.encode())
    ok_p = hmac.compare_digest(password.encode(), want_p.encode())
    return ok_u and ok_p


def new_session(username: str) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    db.ex("INSERT INTO sessions(token, username, created_at, expires_at) VALUES(?,?,?,?)",
          (token, username, now, now + config.SESSION_TTL_SEC))
    db.ex("DELETE FROM sessions WHERE expires_at < ?", (now,))
    return token


def session_user(token: str):
    if not token:
        return None
    r = db.q1("SELECT username, expires_at FROM sessions WHERE token=?", (token,))
    if not r or r["expires_at"] < time.time():
        return None
    return r["username"]


def drop_session(token: str):
    if token:
        db.ex("DELETE FROM sessions WHERE token=?", (token,))


def drop_other_sessions(keep_token: str):
    """Log out every session except the current one — used after a password change."""
    db.ex("DELETE FROM sessions WHERE token != ?", (keep_token or "",))
