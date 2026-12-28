#!/usr/bin/env python3
"""Measure the token ids the corpus actually uses and write data_pkg/vocab_map.npz.

`emb` + `head` are `2*V*C` = 100.66 M of 191.08 M params (52.7%) at V=65536, plus the
CE-chunk logits scale with V. ADD_base_8M only ever touches a couple hundred distinct ids
-- but scattered across the byte-level vocab (max id ~41,693), so "shrink V" is only a
one-number change if those ids happen to be a prefix. This script histograms the corpus
`.bin`, unions in the ids the tokenizer emits over eval_data/, picks a mode (see
sow_math_vocab), and writes the map the trainer/eval/infer consume.

Read-only on the corpus. Nothing is trained here.

  python3 scripts/vocab_usage.py                  # auto: prefix if it already saves >=75%
  python3 scripts/vocab_usage.py --mode compact   # force compaction
  python3 scripts/vocab_usage.py --mode prefix    # force a prefix shrink
"""
import os
import sys
import glob
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tokenizer"))
from sow_math_vocab import (MAP_FILENAME, OLD_VOCAB, save_vocab_map, sha1_of)

DEFAULT_BIN_PATTERNS = [
    os.path.join(ROOT, "data_pkg*", "*.bin"),
    os.path.join(ROOT, "..", "2.0", "sow-math", "data_pkg*", "*.bin"),
    os.path.join(ROOT, "..", "..", "2.0", "sow-math", "data_pkg*", "*.bin"),
]


def find_bins(patterns):
    hits = []
    for pat in patterns:
        hits += glob.glob(pat, recursive=True)
    seen, out = set(), []
    for p in hits:
        r = os.path.realpath(p)
        if r not in seen and os.path.isfile(r) and os.path.getsize(r) > 1_000_000:
            seen.add(r)
            out.append(p)
    out.sort(key=os.path.getsize, reverse=True)
    return out


def corpus_histogram(bins):
    counts = np.zeros(OLD_VOCAB, dtype=np.int64)
    tokens = 0
    for p in bins:
        a = np.memmap(p, dtype=np.uint16, mode="r")
        counts += np.bincount(a, minlength=OLD_VOCAB)
        tokens += len(a)
        del a
    return counts, tokens


def eval_ids(eval_files):
    from sow_tokenizer import TRIE_TOKENIZER
    tok = TRIE_TOKENIZER(os.path.join(ROOT, "tokenizer", "sow_vocab.txt"))
    ids = set()
    per = {}
    for p in eval_files:
        got = set()
        with open(p) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                got.update(tok.encode(json.loads(ln)["text"]))
        per[os.path.basename(p)] = got
        ids |= got
    return ids, per


def peak_rows(vocabs):
    """Best-effort peak table via the trainer's own planner (single source of truth)."""
    try:
        import torch
        import sow_math_train_fp32 as T
    except Exception as e:                                    # noqa: BLE001
        print(f"[peak] trainer import failed ({type(e).__name__}: {e}); skipping the peak table")
        return
    dts = {"bf16": torch.bfloat16, "fp32": None}
    print(f"[peak] planner peak (ctx {T.CFG['ctx_len']}, micro_bsz {T.CFG['micro_bsz']}, "
          f"grad_cp {T.CFG['grad_cp']}, budget {T.CFG['vram_budget_gb']:.2f}GB)")
    for req, dt in dts.items():
        for V in vocabs:
            cfg = dict(T.CFG, vocab_size=int(V), dtype=req, bf16=(dt is not None), compute_dt=dt)
            if dt is None:
                cfg["head_bf16"] = False
                cfg["use_fused"] = False
            P = T.n_params(cfg["n_layer"], cfg["n_embd"], cfg["vocab_size"])
            pk = T.predict_peak_gb(cfg)
            print(f"[peak]   {req}: vocab {int(V):>6} -> params {P/1e6:7.2f}M "
                  f"static {12*P/1e9:5.2f}GB peak {pk:5.2f}GB "
                  f"{'OK' if pk <= cfg['vram_budget_gb'] else 'OVER'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=None,
                    help="corpus .bin globs/files (default: the trainer's discovery paths)")
    ap.add_argument("--eval", nargs="*", default=None,
                    help="eval .jsonl globs/files (default: eval_data/*.jsonl)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data_pkg", MAP_FILENAME))
    ap.add_argument("--mode", choices=("auto", "prefix", "compact"), default="auto")
    ap.add_argument("--max-prefix", type=int, default=16384,
                    help="auto picks prefix while max_id+1 <= this (it then saves >=75%% of the "
                         "vocab footprint); above it, compacting wins")
    ap.add_argument("--no-peak", action="store_true")
    args = ap.parse_args()

    patterns = args.data if args.data else DEFAULT_BIN_PATTERNS
    bins = find_bins(patterns)
    if not bins:
        sys.exit(f"[vocab] no corpus .bin found in {patterns}")
    eval_files = args.eval if args.eval else sorted(glob.glob(os.path.join(ROOT, "eval_data", "*.jsonl")))

    counts, tokens = corpus_histogram(bins)
    used = np.nonzero(counts)[0]
    old_max, distinct = int(used.max()), int(len(used))
    print(f"[vocab] corpus: {len(bins)} file(s), {tokens:,} tokens")
    for p in bins:
        print(f"[vocab]   {os.path.getsize(p)//2:>12,} tok  {p}")
    print(f"[vocab] used ids: distinct={distinct}  min={int(used.min())}  max={old_max}  "
          f"(vocab declared {OLD_VOCAB}; {old_max+1-distinct} ids below max are never used)")

    ev_ids, per = eval_ids(eval_files) if eval_files else (set(), {})
    if ev_ids:
        outside = sorted(ev_ids - set(used.tolist()))
        for name, got in per.items():
            print(f"[vocab]   eval {name}: {len(got)} ids, {len(got - set(used.tolist()))} outside corpus")
        print(f"[vocab] eval ids outside the corpus set (would map to UNK): {len(outside)}")
    m_need = max([old_max] + list(ev_ids)) if ev_ids else old_max

    if args.mode == "auto":
        mode = "prefix" if m_need + 1 <= args.max_prefix else "compact"
        why = (f"max_id+1={m_need+1} <= {args.max_prefix}" if mode == "prefix"
               else f"max_id+1={m_need+1} > {args.max_prefix}")
    else:
        mode, why = args.mode, "forced"
    print(f"[vocab] mode={mode}  ({why})")

    if mode == "prefix":
        vocab_size = m_need + 1
        fwd = inv = None
    else:
        compact = sorted(int(i) for i in used)                # 0 (EOD) is the smallest, so it stays 0
        unk = len(compact)
        fwd = np.full(OLD_VOCAB, unk, dtype=np.int64)
        fwd[compact] = np.arange(len(compact), dtype=np.int64)
        inv = np.array(compact + [0], dtype=np.int64)         # UNK decodes as 0 = end-of-doc
        vocab_size = unk + 1

    vsha = sha1_of(os.path.join(ROOT, "tokenizer", "sow_vocab.txt"))
    save_vocab_map(args.out, mode, vocab_size, old_max, distinct, tokens, bins, vsha, fwd, inv)
    print(f"[vocab] vocab_size {OLD_VOCAB} -> {vocab_size}  (-{100*(1-vocab_size/OLD_VOCAB):.1f}% of "
          f"emb+head, {100*(1-vocab_size/OLD_VOCAB):.1f}% of the CE chunk)")
    print(f"[vocab] wrote {args.out}  (sha1(sow_vocab.txt)={vsha[:12]})")

    if not args.no_peak:
        peak_rows([OLD_VOCAB, vocab_size])
        print("[vocab] the graded check is still `sow_math_train_fp32.py --plan` on the real card")


if __name__ == "__main__":
    main()
