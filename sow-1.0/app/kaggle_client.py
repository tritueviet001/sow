"""Kaggle REST client for the new KGAT bearer tokens.

Grown from scripts/kg.py in the son-of-wall repo: the pip `kaggle` CLI only speaks the
legacy kaggle.json basic auth and cannot use a KGAT_* token at all, so the calls are
made by hand. The endpoint paths and verbs below are the ones the official kagglesdk
declares, checked against the live API.
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from . import config


class KaggleError(RuntimeError):
    def __init__(self, status, body, path):
        super().__init__(f"HTTP {status} on {path}: {str(body)[:400]}")
        self.status = status
        self.body = body
        self.path = path


CHUNK = 64 * 1024 * 1024   # GCS resumable chunks must be a multiple of 256 KiB


class KaggleClient:
    def __init__(self, token, timeout=120):
        self.token = token
        self.timeout = timeout
        self._username = None

    # -- plumbing ---------------------------------------------------------------

    def _call(self, path, payload=None, params=None, method=None, timeout=None, soft=False):
        url = f"{config.KAGGLE_BASE}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                status, body = resp.status, resp.read().decode()
        except urllib.error.HTTPError as e:
            status, body = e.code, e.read().decode()
        except urllib.error.URLError as e:
            raise KaggleError(0, str(e.reason), path) from e
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = body
        if status >= 400 and not soft:
            raise KaggleError(status, parsed, path)
        # Kaggle also reports failure with HTTP 200 and an "error" key.
        if not soft and isinstance(parsed, dict) and parsed.get("error"):
            raise KaggleError(status, parsed["error"], path)
        return (status, parsed) if soft else parsed

    # -- identity & quota -------------------------------------------------------

    def whoami(self):
        """Resolve the account's username.

        There is no /users/me for a KGAT token, so it is read off the first kernel or
        dataset on the profile. An account with neither cannot be resolved; the UI then
        asks for the username to be typed in.
        """
        if self._username:
            return self._username
        r = self._call("kernels/list", params={"group": "profile", "pageSize": 1})
        if isinstance(r, list) and r:
            self._username = r[0]["ref"].split("/")[0]
            return self._username
        r = self._call("datasets/list", params={"group": "my", "pageSize": 1}, soft=True)[1]
        if isinstance(r, list) and r:
            ref = r[0].get("ref") or ""
            if "/" in ref:
                self._username = ref.split("/")[0]
                return self._username
        return None

    def quota(self):
        """GPU/TPU seconds used and allowed in the current weekly window."""
        r = self._call("kernels/quota")

        def dur(d):
            if not isinstance(d, dict):
                return 0.0
            return float(d.get("seconds", 0)) + float(d.get("nanos", 0)) / 1e9

        gpu = r.get("gpuQuota") or {}
        tpu = r.get("tpuQuota") or {}
        return {
            "refresh_time": r.get("quotaRefreshTime"),
            "gpu_used_s": dur(gpu.get("timeUsed")),
            "gpu_reserved_s": dur(gpu.get("timeReserved")),
            "gpu_total_s": dur(gpu.get("totalTimeAllowed")),
            "tpu_used_s": dur(tpu.get("timeUsed")),
            "tpu_total_s": dur(tpu.get("totalTimeAllowed")),
        }

    # -- kernels ----------------------------------------------------------------

    def list_kernels(self, page=1, page_size=50, sort_by="dateRun", search=None, user=None):
        """Notebooks on the profile, newest run first by default.

        The list payload leaves isPrivate at its zero value (hasIsPrivate is false), so
        privacy has to come from kernel_meta() per notebook — see enrich_kernels().
        """
        return self._call("kernels/list", params={
            "group": "profile", "page": page, "pageSize": page_size,
            "sortBy": sort_by, "search": search, "user": user,
        })

    def kernel_meta(self, owner, slug):
        """Full metadata for one notebook, including isPrivate and its attached datasets."""
        r = self._call("kernels/pull", params={"userName": owner, "kernelSlug": slug})
        return (r or {}).get("metadata") or {}

    def kernel_source(self, owner, slug):
        r = self._call("kernels/pull", params={"userName": owner, "kernelSlug": slug})
        blob = (r or {}).get("blob") or {}
        return blob.get("source") or blob.get("sourceNullable") or ""

    def kernel_status(self, owner, slug):
        r = self._call("kernels/status", params={"userName": owner, "kernelSlug": slug}, soft=True)[1]
        if not isinstance(r, dict):
            return {"status": "unknown", "failureMessage": str(r)[:200]}
        return r

    def delete_kernel(self, owner, slug):
        return self._call(f"kernels/delete/{owner}/{slug}")

    def kernel_output(self, owner, slug):
        return self._call("kernels/output", params={"userName": owner, "kernelSlug": slug},
                          timeout=300)

    def kernel_log(self, owner, slug, tail=None):
        """The run log as plain text. Kaggle returns it as a JSON array of {data: ...}."""
        out = self.kernel_output(owner, slug)
        raw = out.get("logNullable") or out.get("log") or ""
        try:
            parts = [e.get("data", "") for e in json.loads(raw)]
            text = "".join(parts)
        except (json.JSONDecodeError, TypeError, AttributeError):
            text = raw if isinstance(raw, str) else str(raw)
        if tail:
            lines = text.splitlines()
            text = "\n".join(lines[-tail:])
        return text

    def push_kernel(self, owner, slug, source, title=None, datasets=None, gpu=True,
                    private=True, internet=True):
        """Save a script kernel and queue a run. Returns Kaggle's response.

        Kaggle derives the kernel's slug from `newTitle`, not from the `slug` field, so a
        title of "my job s1" creates my-job-s1 and every later status/log call against the
        slug we asked for fails with a 403. The title is forced to the slug here, and
        callers should still trust the `ref` in the response over what they sent.
        """
        payload = {
            "slug": f"{owner}/{slug}",
            "newTitle": slug,
            "text": source,
            "language": "python",
            "kernelType": "script",
            "isPrivate": private,
            "enableGpu": gpu,
            "enableTpu": False,
            "enableInternet": internet,
            "datasetDataSources": datasets or [],
            "kernelDataSources": [],
            "competitionDataSources": [],
            "modelDataSources": [],
            "categoryIds": [],
        }
        return self._call("kernels/push", payload=payload, timeout=300)

    # -- datasets ---------------------------------------------------------------

    def list_datasets(self, user, page=1, page_size=50, sort_by="updated", search=None):
        """Datasets owned by `user`, newest updated first.

        group=user with an explicit user is the combination that actually returns rows;
        group=my comes back empty for a KGAT token.
        """
        return self._call("datasets/list", params={
            "group": "user", "user": user, "page": page, "pageSize": page_size,
            "sortBy": sort_by, "search": search,
        })

    def dataset_files(self, owner, slug):
        r = self._call(f"datasets/list/{owner}/{slug}", soft=True)[1]
        if isinstance(r, dict):
            return r.get("datasetFiles") or r.get("files") or []
        return r if isinstance(r, list) else []

    def delete_dataset(self, owner, slug):
        return self._call(f"dataset/{owner}/{slug}/delete", payload={}, method="POST")

    # -- dataset upload (used only by the server-side checkpoint fallback) --------

    @staticmethod
    def _put(url, body, headers, timeout=1800):
        req = urllib.request.Request(url, data=body, method="PUT", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, dict(resp.headers)
        except urllib.error.HTTPError as e:
            # 308 "Resume Incomplete" is the normal answer to every chunk but the last.
            return e.code, dict(e.headers)

    def _uploaded_bytes(self, url, total):
        status, headers = self._put(url, b"", {
            "Content-Length": "0", "Content-Range": f"bytes */{total}"}, timeout=120)
        if status in (200, 201):
            return total
        rng = headers.get("Range")
        if status == 308 and rng and rng.startswith("bytes=0-"):
            return int(rng.split("-")[1]) + 1
        return 0

    def upload_blob(self, path, tries=5, progress=None):
        size = os.path.getsize(path)
        info = self._call("blobs/upload", payload={
            "type": "dataset", "name": os.path.basename(path), "contentLength": size,
            "lastModifiedEpochSeconds": int(os.path.getmtime(path))})
        url = info["createUrl"]
        sent = fails = 0
        with open(path, "rb") as f:
            while sent < size:
                f.seek(sent)
                chunk = f.read(min(CHUNK, size - sent))
                end = sent + len(chunk) - 1
                status, _ = self._put(url, chunk, {
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {sent}-{end}/{size}"})
                if status in (200, 201, 308):
                    sent, fails = end + 1, 0
                    if progress:
                        progress(sent, size)
                    continue
                fails += 1
                if fails > tries:
                    raise KaggleError(status, f"gave up uploading {path} at byte {sent}", "blobs")
                time.sleep(5 * fails)
                # Resume from GCS's own count: a failed PUT may still have landed
                # partially, and resending from the wrong offset corrupts the object.
                sent = self._uploaded_bytes(url, size)
        return info["token"]

    def publish_dataset(self, owner, slug, paths, title=None, notes="update",
                        public=False, delete_old=True, progress=None):
        """Upload `paths` as a new version of owner/slug, creating the dataset if needed."""
        files = [{"token": self.upload_blob(p, progress=progress)} for p in paths]
        status, r = self._call(f"datasets/create/version/{owner}/{slug}", payload={
            "versionNotes": notes, "files": files, "categoryIds": [], "convertToCsv": False,
            "deleteOldVersions": delete_old}, timeout=600, soft=True)
        if status == 200 and isinstance(r, dict) and not r.get("error"):
            return r
        # Kaggle answers a version request on a missing dataset with an error rather than
        # creating one, so anything that is not a clean success falls through to create.
        return self._call("datasets/create/new", payload={
            "title": title or slug, "slug": slug, "ownerSlug": owner,
            "licenseName": "CC0-1.0", "isPrivate": not public, "files": files,
            "categoryIds": [], "convertToCsv": False}, timeout=600)


def normalize_ref(ref, fallback=None):
    """Turn whatever `kernels/push` calls a ref into `owner/slug`.

    Kaggle answers a push with `"ref": "/code/owner/slug"` — a URL path, not the
    owner/slug pair every other endpoint wants. Storing it verbatim makes `owner` empty on
    the next `ref.split("/", 1)`, and from then on every status and log call for that
    session fails: the run keeps training and the console goes blind. Anything that still
    does not look like owner/slug falls back to what the caller asked for.
    """
    ref = (ref or "").strip().strip("/")
    for prefix in ("code/", "kernels/", "c/"):
        if ref.startswith(prefix):
            ref = ref[len(prefix):]
    parts = [p for p in ref.split("/") if p]
    if len(parts) == 2:
        return "/".join(parts)
    return fallback


RUNNING_STATES = {"running", "queued", "pending"}


def is_running(status: str) -> bool:
    return (status or "").lower() in RUNNING_STATES
