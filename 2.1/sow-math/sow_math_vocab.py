"""Vocabulary compaction map, shared by the trainer, the eval and the inference scripts.

`emb` + `head` are `2*V*C` params -- 100.66 M of 191.08 M (52.7%) at V=65536 -- while the
ADD_base_8M corpus only ever touches a couple hundred distinct token ids. They are spread
over the whole byte-level vocab (max id 41,693), so the trainer reads a `vocab_map.npz`
sitting next to the corpus and shrinks V to what is actually used, which cuts both the
static term (master fp32 + AdamW, 12 B/param) and the CE-chunk logits.

Two modes (scripts/vocab_usage.py picks one):

  prefix  -- the used ids are (near) contiguous, so V = max_id + 1 and every id passes
             through unchanged. No tables, and nothing outside the model config changes.
  compact -- the used ids are scattered, so `fwd` renumbers them to 0..D-1 and `inv` maps
             a generated index back to the real token id for `tok.decode`. The remap is
             applied in exactly ONE place while training (Sampler._load) and at the
             encode/decode boundary in eval/infer.

The map belongs to the DATA, not to a checkpoint (the final .pth is a bare state dict), so
it lives in data_pkg/ and is discovered the same way the .bin is.
"""
import os
import glob
import hashlib

import numpy as np

MAP_FILENAME = "vocab_map.npz"
OLD_VOCAB = 65536          # the byte-level vocab the tokenizer/meta declare; ids are uint16


def sha1_of(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _map_candidates(explicit, data_files):
    if explicit:
        return [explicit] if os.path.isfile(explicit) else []
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    for pat in (os.path.join(here, "data_pkg*", MAP_FILENAME),
                os.path.join(here, "..", "2.0", "sow-math", "data_pkg*", MAP_FILENAME),
                os.path.join(here, "..", "..", "2.0", "sow-math", "data_pkg*", MAP_FILENAME)):
        cands += glob.glob(pat)
    for p in (data_files or []):
        cands += glob.glob(os.path.join(os.path.dirname(os.path.abspath(p)), MAP_FILENAME))
    seen, out = set(), []
    for c in cands:
        r = os.path.realpath(c)
        if r not in seen and os.path.isfile(r):
            seen.add(r)
            out.append(c)
    return out


def find_vocab_map(explicit="", data_files=None):
    """The map to use, or None. `explicit` wins; otherwise the first data_pkg one found."""
    cands = _map_candidates(explicit, data_files)
    return cands[0] if cands else None


def resolve_vocab_map(weights_path="", explicit="", want_vocab=None):
    """The map to load for a checkpoint: `explicit`, else the copy next to the weights (the trainer
    drops one beside the final .pth), else whatever data_pkg has.

    `want_vocab` is the checkpoint's emb row count: a map whose vocab_size disagrees is SKIPPED (not
    applied), so evaluating an old 65536-row checkpoint next to a compact map keeps working -- only
    an explicit --vocab-map is allowed to be a hard error."""
    if explicit:
        m = load_vocab_map(explicit)
        if m is not None and want_vocab is not None and m["vocab_size"] != want_vocab:
            raise SystemExit(f"[vocab] {explicit} has vocab_size {m['vocab_size']} but this "
                             f"checkpoint's emb has {want_vocab} rows")
        return m
    cands = ([os.path.join(os.path.dirname(os.path.abspath(weights_path)), MAP_FILENAME)]
             if weights_path else []) + _map_candidates("", None)
    for c in cands:
        if not os.path.isfile(c):
            continue
        m = load_vocab_map(c)
        if m is not None and (want_vocab is None or m["vocab_size"] == want_vocab):
            return m
    return None


def load_vocab_map(path, data_files=None, strict=True):
    """Load a map (None when `path` is empty), validating it against the corpus it will train on.

    A mismatch is FATAL on purpose: a map built from a different corpus would renumber the
    wrong ids and the loss curve would look perfectly healthy while the model learns nothing.
    """
    if not path:
        return None
    z = np.load(path, allow_pickle=False)
    m = {
        "mode": str(z["mode"]),
        "vocab_size": int(z["vocab_size"]),
        "old_max": int(z["old_max"]),
        "distinct": int(z["distinct"]),
        "corpus_tokens": int(z["corpus_tokens"]),
        "sources": [str(s) for s in z["sources"]],
        "vocab_sha1": str(z["vocab_sha1"]),
        "fwd": z["fwd"].astype(np.int64) if "fwd" in z.files else None,
        "inv": z["inv"].astype(np.int64) if "inv" in z.files else None,
    }
    m["sha1"] = sha1_of(path)          # identity of the MAP itself (the trainer's inline copy too)
    assert m["mode"] in ("prefix", "compact"), f"{path}: unknown mode {m['mode']!r}"
    if m["mode"] == "compact":
        assert m["fwd"] is not None and m["inv"] is not None, f"{path}: compact map without tables"
        assert m["fwd"].shape == (OLD_VOCAB,), f"{path}: fwd is {m['fwd'].shape}, want ({OLD_VOCAB},)"
        assert m["inv"].shape == (m["vocab_size"],), \
            f"{path}: inv {m['inv'].shape} != vocab_size {m['vocab_size']}"
    if strict and data_files is not None:
        n = int(sum(os.path.getsize(os.path.realpath(p)) for p in data_files)) // 2
        if n != m["corpus_tokens"]:
            raise SystemExit(
                f"[vocab] FATAL: {path} was built from {m['corpus_tokens']:,} tokens but this corpus "
                f"has {n:,}. Re-run scripts/vocab_usage.py against the corpus you are training on.")
    return m


def save_vocab_map(path, mode, vocab_size, old_max, distinct, corpus_tokens, sources,
                   vocab_sha1, fwd=None, inv=None):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    kw = dict(mode=mode, vocab_size=vocab_size, old_max=old_max, distinct=distinct,
              corpus_tokens=corpus_tokens, sources=np.array(list(sources), dtype=str),
              vocab_sha1=vocab_sha1)
    if fwd is not None:
        kw["fwd"] = np.asarray(fwd, dtype=np.int64)
    if inv is not None:
        kw["inv"] = np.asarray(inv, dtype=np.int64)
    # compressed: `fwd` is a 65,536-entry table that is almost entirely the one UNK value, so it
    # deflates to a few KB -- small enough to sit in git next to the tokenizer it goes with.
    np.savez_compressed(path, **kw)
