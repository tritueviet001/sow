#!/usr/bin/env python3
"""Export a sow-ternary checkpoint to the binary format the static WebGPU Space reads.

Run by hand, once per checkpoint you want the browser to serve — this is not something
either Space runs. It downloads the raw fp32 checkpoint (same file deploy/space/app.py
loads), reuses sow_ternary_packed_io.export_packed() to get the exact 2-bit-ternary +
fp16-dense representation the Python engines already understand, and repacks that into
one flat binary file a browser can fetch and mmap-read with a DataView — no pickle, no
numpy, no server.

Layout of the output file:
    [4 bytes] little-endian uint32: header length in bytes
    [header]  UTF-8 JSON: {"arch": {...}, "tensors": {name: {kind, shape, dtype,
              alpha?, offset, length}}}
    [blob]    every tensor's raw bytes back to back, each padded to a 4-byte boundary;
              "ternary" tensors are the packed uint8 codes from pack_codes() (4 codes/
              byte, unpack with the same LUT as sow_ternary_packed_io.unpack_codes and
              scale by "alpha"); "dense" tensors are plain IEEE-754 binary16 (fp16),
              row-major, matching torch's .half().numpy().tobytes().

The vocab is exported separately (--vocab-out) as JSON pairs [id, base64(bytes)] read
straight from TRIE_TOKENIZER.idx2token, so the browser tokenizer can't drift from the
Python one no matter how sow_vocab.txt's line format is spelled.
"""
import os
import sys
import json
import base64
import struct
import argparse

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..", "engines", "sow_ternary")
sys.path.insert(0, ENGINE)

from sow_ternary_infer import get_tokenizer, is_backbone_linear  # noqa: E402
from sow_ternary_packed_io import load_any, export_packed  # noqa: E402

DEFAULT_REPO = "tritueviet/sow-ternary-mini-identity-relay"
DEFAULT_FILE = "sow-ternary-final.pth"


def pad4(n):
    return (-n) % 4


def build_arch(sd):
    n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    vocab_size, n_embd = sd["emb.weight"].shape
    n_head, head_size = sd["blocks.0.att.r_k"].shape
    return {"n_layer": n_layer, "n_embd": n_embd, "n_head": n_head,
            "head_size": head_size, "vocab_size": vocab_size}


def export_weights(weights_path, out_path):
    print(f"[load] {weights_path}")
    sd, already_ternary = load_any(weights_path)
    if already_ternary:
        sys.exit("checkpoint is already 2-bit packed — point --weights at the raw "
                  "*-final.pth instead, export_packed() needs dense fp32 backbone weights")
    arch = build_arch(sd)
    print(f"[arch] {arch['n_layer']}L d{arch['n_embd']} {arch['n_head']}h "
          f"vocab {arch['vocab_size']}")

    packed = export_packed(sd)  # {"magic", "packed": {k: {codes, shape, alpha}}, "dense": {k: half tensor}}

    tensors = {}
    blob = bytearray()

    for name, p in sorted(packed["packed"].items()):
        assert is_backbone_linear(name)
        data = p["codes"].numpy().tobytes()
        offset = len(blob)
        blob += data
        blob += b"\x00" * pad4(len(data))
        tensors[name] = {"kind": "ternary", "shape": list(p["shape"]), "dtype": "u8",
                          "alpha": float(p["alpha"]), "offset": offset, "length": len(data)}

    for name, t in sorted(packed["dense"].items()):
        data = t.numpy().tobytes()
        offset = len(blob)
        blob += data
        blob += b"\x00" * pad4(len(data))
        tensors[name] = {"kind": "dense", "shape": list(t.shape), "dtype": "f16",
                          "offset": offset, "length": len(data)}

    header = json.dumps({"arch": arch, "tensors": tensors}, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        f.write(blob)

    n_ternary = len(packed["packed"])
    total = 4 + len(header) + len(blob)
    print(f"[write] {out_path} — {n_ternary} ternary matrices, "
          f"{len(packed['dense'])} dense tensors, {total/1e6:.1f} MB total "
          f"(header {len(header)/1e3:.1f} KB)")


def export_vocab(vocab_out):
    tok = get_tokenizer()
    pairs = [[idx, base64.b64encode(b).decode("ascii")]
             for idx, b in sorted(tok.idx2token.items())]
    with open(vocab_out, "w", encoding="utf-8") as f:
        json.dump(pairs, f, separators=(",", ":"))
    print(f"[write] {vocab_out} — {len(pairs)} tokens")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO,
                    help="HF model repo to pull the checkpoint from if --weights is not a local file")
    ap.add_argument("--file", default=DEFAULT_FILE, help="filename inside --repo")
    ap.add_argument("--weights", default=None, help="local checkpoint path (skips the Hub download)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "web_export", "sow-ternary-web.bin"))
    ap.add_argument("--vocab-out", default=os.path.join(HERE, "..", "data", "web_export", "sow_vocab.json"))
    args = ap.parse_args()

    weights_path = args.weights
    if weights_path is None:
        from huggingface_hub import hf_hub_download
        print(f"[fetch] {args.repo}/{args.file}")
        weights_path = hf_hub_download(args.repo, args.file)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    export_weights(weights_path, args.out)
    export_vocab(args.vocab_out)


if __name__ == "__main__":
    main()
