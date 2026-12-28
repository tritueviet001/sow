"""Hugging Face Hub client — plain REST, no huggingface_hub dependency on the server.

Only three things are needed here: prove a token is valid, list the files in a dataset
repo so the user can pick a .bin/.idx pair, and create/inspect the repo the checkpoints
are relayed through. The heavy transfers all happen inside the Kaggle kernel, which
does install huggingface_hub.
"""
import json
import urllib.error
import urllib.parse
import urllib.request

from . import config, logging_setup

log = logging_setup.get("hf")


class HFError(RuntimeError):
    pass


def _call(path, token=None, method="GET", payload=None, timeout=60, want_headers=False):
    url = f"{config.HF_BASE}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    log.debug("%s %s", method, path)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            resp_headers = dict(resp.headers)
    except urllib.error.HTTPError as e:
        detail = e.read().decode()[:300]
        log.warning("HTTP %s on %s: %s", e.code, path, detail)
        raise HFError(f"HTTP {e.code} on {path}: {detail}") from e
    except urllib.error.URLError as e:
        log.warning("cannot reach huggingface.co for %s: %s", path, e.reason)
        raise HFError(f"cannot reach huggingface.co: {e.reason}") from e
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        parsed = body
    return (parsed, resp_headers) if want_headers else parsed


def whoami(token):
    r = _call("/api/whoami-v2", token=token)
    return {
        "name": r.get("name"),
        "type": r.get("type"),
        "orgs": [o.get("name") for o in (r.get("orgs") or [])],
        "can_write": bool((r.get("auth") or {}).get("accessToken", {}).get("role") in
                          (None, "write", "fineGrained")),
    }


def list_repo_files(repo_id, token=None, repo_type="dataset", revision="main",
                    max_pages=40):
    """Every file in a repo, with size where the Hub reports one.

    The tree endpoint pages at 50 entries and points at the next page with a Link header.
    Following it is not optional: the dataset this project trains from has hundreds of
    entries, and reading only the first page left the .bin invisible in the UI's picker —
    the repo looked as if it did not contain the file.
    """
    prefix = "/api/datasets" if repo_type == "dataset" else "/api/models"
    rev = urllib.parse.quote(revision, safe="")
    # ?recursive=1 walks subdirectories; expand=1 is what makes the Hub report LFS sizes,
    # which is how a .bin's size is known.
    path = f"{prefix}/{repo_id}/tree/{rev}?recursive=1&expand=1"
    out, pages = [], 0
    while path and pages < max_pages:
        r, headers = _call(path, token=token, want_headers=True)
        pages += 1
        if not isinstance(r, list):
            raise HFError(f"unexpected tree response for {repo_id}: {str(r)[:200]}")
        for e in r:
            if e.get("type") != "file":
                continue
            out.append({
                "path": e.get("path"),
                "size": e.get("size") or (e.get("lfs") or {}).get("size") or 0,
            })
        path = _next_link(headers.get("Link") or headers.get("link"))
    if pages >= max_pages and path:
        log.warning("%s: stopped after %d tree pages (%d files); there is more",
                    repo_id, pages, len(out))
    return out


def _next_link(header):
    """The path out of a `Link: <url>; rel="next"` header, or None.

    Returned as a path because _call prefixes the host itself; a full URL from the header
    would end up doubled.
    """
    if not header:
        return None
    for part in header.split(","):
        bits = part.split(";")
        if len(bits) < 2 or 'rel="next"' not in part:
            continue
        url = bits[0].strip().strip("<>")
        if url.startswith(config.HF_BASE):
            return url[len(config.HF_BASE):]
        return url
    return None


def repo_exists(repo_id, token=None, repo_type="dataset"):
    prefix = "/api/datasets" if repo_type == "dataset" else "/api/models"
    try:
        _call(f"{prefix}/{repo_id}", token=token)
        return True
    except HFError:
        return False


def create_repo(repo_id, token, repo_type="dataset", private=True):
    """Create the repo if it is not there yet. Returns True when it created one."""
    if repo_exists(repo_id, token=token, repo_type=repo_type):
        return False
    if "/" not in repo_id:
        raise HFError(f"repo id must be owner/name, got {repo_id!r}")
    owner, name = repo_id.split("/", 1)
    _call("/api/repos/create", token=token, method="POST", payload={
        "name": name, "organization": owner, "type": repo_type, "private": private})
    return True


def resolve_url(repo_id, path, repo_type="dataset", revision="main"):
    kind = "datasets/" if repo_type == "dataset" else ""
    return f"{config.HF_BASE}/{kind}{repo_id}/resolve/{revision}/{urllib.parse.quote(path)}"
