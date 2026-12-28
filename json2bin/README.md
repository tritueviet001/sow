# json2bin — fork used by sow-math

Upstream: <https://github.com/cahya-wirawan/json2bin> v0.3.0, Apache-2.0 (see `LICENSE.txt`).
This directory is a vendored copy of the published crate source (the crates.io tarball of 0.3.0, which
is byte-identical to `main` at the time of forking), with local patches. The upstream README follows at
the bottom.

A fast multithreading Jsonl converter to RWKV binidx files written in Rust.

## Why this fork exists

Upstream converts a `{"text": ...}` jsonl into RWKV binidx (`.bin` + `.idx`) using the World tokenizer
compiled into `rwkv-tokenizer`, in file order. That is not a drop-in replacement for
`sow_math_prepare.py`, so this fork adds four things and fixes two bugs.

| change | why |
|---|---|
| `--vocab <FILE>` | upstream hardcoded `WorldTokenizer::new(None)`, so the vocab could not be pinned. It now loads `tokenizer/sow_vocab.txt` explicitly. |
| `--doc-suffix <STR>` (default `"\n\n"`) | `sow_math_prepare.py` appends `"\n\n"` to every document before tokenizing. Without it every document is exactly one token short (token 261) and the `.bin` no longer matches the corpus the model was trained on. |
| `--shuffle-seed <N>` (default `42`) | **required for this dataset.** `ADD_base_8M` is emitted in operand order, so an unshuffled 512-token window is ~28 near-identical problems and the gradients are massively correlated. Upstream had no shuffle at all; `0` restores upstream's keep-file-order behaviour. |
| **BUGFIX** `--output-dir` | The writer threads derived their output directory from the *input* path while the merge step read from `-o`. Pointing `-o` anywhere else wrote the part files next to the input and then panicked with `No such file or directory`. The directory is now resolved once in `main()` and passed to the threads. |
| **BUGFIX** thread boundaries | A thread used to unconditionally discard the line it landed on after its forward-skip, and stopped once its byte counter passed `file_size/threads`. When a boundary fell **exactly on a line start**, that line was discarded by the thread below and never claimed by the thread above: **one document silently vanished per aligned boundary.** Repro — 8 lines of exactly 32 bytes: `-t 2` kept 7 documents, `-t 4` kept 5. Threads now own the lines whose first byte falls in `[start, end)`, the preceding byte is inspected to tell "already at a line start" from "mid-line", and the last thread has no upper bound so the tail of a file whose size is not divisible by the thread count is still read. After the fix every thread count keeps all 8. |
| **PERF** `memmap2` | The shuffled emit copies documents out of the part files in random order. With `seek`+`read` that is one syscall per document: **358 s** for 8M documents. Mapping the parts turns it into a memcpy: **4,7 s**. |

### How the shuffle is implemented

Documents are tokenized into per-thread part files exactly as upstream does, then `shuffle_indices()`
builds a seeded splitmix64 → Fisher-Yates permutation of the global document ids (the parts concatenate
in thread order, and the per-thread doc sizes give every document one global id). The output `.bin` is
written by copying each document out of its mapped part file, and the `.idx` doc-size table is written
in the same permuted order so the index still describes the bin. `--shuffle-seed 0` keeps the original
fully-streaming merge path and its memory profile.

The seed-42 `.bin` is *not* byte-identical to the numpy-shuffled `data_pkg/math_add8m.bin` in the
parent directory — a different RNG means a different, equally valid permutation. The document sets are
identical; the sow-math README records the comparison that proves it.

## Build and install

```bash
cd json2bin
cargo build --release            # -> target/release/json2bin
cargo install --path .           # also drops it in ~/.cargo/bin (replaces an upstream install)
```

## Usage for sow-math

```bash
cd <sow-math>
../../json2bin/target/release/json2bin \
    -i raw/ADD_base_8M.jsonl \
    -o data_pkg \
    --vocab tokenizer/sow_vocab.txt \
    --shuffle-seed 42 \
    -t 8
```

`--doc-suffix` already defaults to `"\n\n"`, matching `sow_math_prepare.py`. The output is
`data_pkg/ADD_base_8M.bin` plus a `.idx`; rename the `.bin` to `math_add8m.bin` to drop it in next to
the config default in `sow_math_train.py`.

## Measured on `ADD_base_8M` (7.992.002 documents, 418.977.396 B)

| | time | output |
|---|---|---|
| `sow_math_prepare.py` (15 procs) | 41,5 s | 290.958.068 B, 145.479.034 tokens |
| json2bin `--shuffle-seed 0` | **0,93 s** | byte-identical to the above (sha256 `7d1da3df…`) |
| json2bin `--shuffle-seed 42` | **4,71 s** | same tokens, shuffled, plus a ~160 MB `.idx` |

The token count is 145.479.034 for every thread count from 1 to 16.

```
$ json2bin -h
Json converter to RWKV binidx file format
Usage: json2bin [OPTIONS] --input <INPUT>

Options:
  -i, --input <INPUT>            Jsonlines file to read
  -o, --output-dir <OUTPUT_DIR>  Output directory for binidx files [default: -]
  -t, --thread <THREAD>          Number of threads [default: 8]
  -v, --verbose                  Verbosity
  -c, --context-length <CONTEXT_LENGTH>  Context Length [default: 4096]
      --vocab <VOCAB>            Vocab file for the World tokenizer
      --doc-suffix <DOC_SUFFIX>  Text appended to every document before tokenizing [default: "\n\n"]
      --shuffle-seed <SEED>      Shuffle documents with this seed; 0 = keep file order [default: 42]
      --no-progress              Disable progress bar
  -h, --help                     Print help
  -V, --version                  Print version
```

## Upstream

Upstream converted a 19 GB English Wikipedia (20231101.en) jsonl to binidx on an M2 Apple machine with
7 threads, and reports being 70x faster than the Python json2binidx:
- Python [json2binidx](https://github.com/Abel2076/json2binidx_tool): 1:01:45 or 5.13 MB/s
- Rust json2bin: 52.64 s or 360.86 MB/s

### Changelog
- Version 0.3.0
  - 50%+ performance increase comparing to the last version 0.2.1
