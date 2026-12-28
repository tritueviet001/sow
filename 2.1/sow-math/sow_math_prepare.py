########################################################################################################
# Convert a large JSONL with a single pre-formatted text field -> flat uint16 token stream (*.bin)
# for the standalone sow trainers. Runs locally, once.
#
# Made for the ADD_base_8M arithmetic corpus, whose 7,992,002 rows are
# already {"text": "User: -999 + -999 = ?\n\nAssistant: -1998"} — i.e. exactly the template
# prepare_data.py builds from prompt/completion pairs, so we only tokenize.
#
# Difference vs sow-ternary/sow_ternary_prepare.py (which handled a 1M-row file): that version read every
# row into a Python list and shuffled the list, costing >1GB RSS at 1M rows and several GB at 8M.
# Here the file is mmap'd and only *line offsets* are held in RAM (8 bytes/row = 64MB at 8M rows);
# the shuffle permutes those offsets, and rows are tokenized in bounded super-chunks. Peak RSS stays
# ~200MB regardless of input size.
#
# SHUFFLING IS NOT OPTIONAL for ADD_base_8M: the file is emitted in operand order (-999+-999,
# -999--999, -999+-998, ...), so an unshuffled token stream gives every 512-token training window
# ~26 near-identical problems -> highly correlated gradients. --shuffle-seed 0 disables it anyway.
#
# Tokenizer: vendored TRIE World tokenizer (tokenizer/, vocab 65536). Token 0 separates documents.
########################################################################################################

import os, sys, json, mmap, argparse
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOKENIZER_DIR = os.path.join(HERE, "tokenizer")
sys.path.insert(0, os.path.abspath(TOKENIZER_DIR))
VOCAB_FILE = os.path.join(TOKENIZER_DIR, "sow_vocab.txt")

_tok = None
def get_tokenizer():
    global _tok
    if _tok is None:
        from sow_tokenizer import TRIE_TOKENIZER
        _tok = TRIE_TOKENIZER(VOCAB_FILE)
    return _tok


def scan_offsets(path):
    """Byte offset of every non-empty line, as one int64 array (8 bytes/row)."""
    offs, pos = [], 0
    with open(path, "rb") as f:
        for ln in f:
            if len(ln.strip()):
                offs.append(pos)
            pos += len(ln)
    return np.asarray(offs, dtype=np.int64)


_mm = None
def _open_mmap(path):
    global _mm
    if _mm is None:
        f = open(path, "rb")
        _mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return _mm


def tokenize_chunk(task):
    """(chunk_index, path, field, offsets) -> (chunk_index, list of uint16 arrays).
    Each worker mmaps the file once and reads only the lines it was assigned."""
    idx, path, field, offs = task
    mm = _open_mmap(path)
    tok = get_tokenizer()
    out = []
    for j, o in enumerate(offs):
        end = mm.find(b"\n", o)
        raw = mm[o:end if end >= 0 else len(mm)]
        t = (json.loads(raw).get(field) or "").strip()
        if not t:
            continue
        t = t + "\n\n"  # trailing blank line as in prepare_data.py's template
        ids = tok.encode(t)
        if idx == 0 and j == 0:
            assert tok.decode(ids) == t, "tokenizer round-trip failed"
            assert all(0 < i < 65536 for i in ids)
        out.append(np.array(ids + [0], dtype=np.uint16))  # 0 = end-of-doc
    return idx, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to .jsonl")
    ap.add_argument("--out", required=True, help="path to output .bin")
    ap.add_argument("--field", default="text", help="JSON field holding the full training text")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--shuffle-seed", type=int, default=42, help="0 = keep file order (see header)")
    ap.add_argument("--nproc", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunk-rows", type=int, default=20000)
    ap.add_argument("--inspect", action="store_true", help="print samples and exit")
    args = ap.parse_args()

    print(f"[scan] indexing lines of {args.input} ...", flush=True)
    offs = scan_offsets(args.input)
    print(f"[scan] {len(offs):,} rows, {os.path.getsize(args.input)/1e6:.0f} MB, "
          f"offset index {offs.nbytes/1e6:.0f} MB RAM")

    if args.shuffle_seed:
        np.random.default_rng(args.shuffle_seed).shuffle(offs)
        print(f"[scan] shuffled row order (seed {args.shuffle_seed})")
    if args.max_rows:
        offs = offs[: args.max_rows]
        print(f"[scan] limited to {len(offs):,} rows")

    if args.inspect:
        for _, arrs in [tokenize_chunk((0, args.input, args.field, offs[:5]))]:
            tok = get_tokenizer()
            for a in arrs:
                print("=" * 100)
                print(f"{len(a)} tokens: {repr(tok.decode([int(i) for i in a[:-1]]))}")
        return

    chunks = [(i, args.input, args.field, offs[s:s + args.chunk_rows])
              for i, s in enumerate(range(0, len(offs), args.chunk_rows))]
    print(f"[tok] {len(chunks)} chunks x {args.chunk_rows} rows on {args.nproc} procs ...", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    results, next_write, token_count, doc_count = {}, 0, 0, 0
    with open(args.out, "wb") as f, Pool(args.nproc) as pool:
        # imap (ordered, chunksize 1) keeps at most a few chunks of results in flight
        for idx, arrs in pool.imap(tokenize_chunk, chunks, chunksize=1):
            results[idx] = arrs
            while next_write in results:
                for a in results.pop(next_write):
                    f.write(a.tobytes())
                    token_count += len(a)
                    doc_count += 1
                next_write += 1
                if next_write % 25 == 0:
                    print(f"[tok] {next_write}/{len(chunks)} chunks, {doc_count/1e6:.2f}M docs, "
                          f"{token_count/1e6:.1f}M tokens", flush=True)

    meta = {
        "source": os.path.basename(args.input),
        "field": args.field,
        "doc_count": doc_count,
        "token_count": token_count,
        "avg_tokens_per_doc": round(token_count / max(1, doc_count), 2),
        "dtype": "uint16",
        "eod_token": 0,
        "vocab": 65536,
        "shuffle_seed": args.shuffle_seed,
    }
    meta_path = args.out.replace(".bin", ".meta.json")
    json.dump(meta, open(meta_path, "w"), indent=2)
    print(f"[done] {token_count:,} tokens, {doc_count:,} docs -> {args.out} "
          f"({os.path.getsize(args.out)/1e9:.2f} GB)")
    print(f"[done] meta -> {meta_path}")
    print(f"[hint] one epoch = {token_count:,} tokens; set exit_tokens (TOTAL across sessions) "
          f"after measuring kt/s on Kaggle")


if __name__ == "__main__":
    main()
