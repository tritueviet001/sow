#!/usr/bin/env python3
# sow-math 2.2 — SOWC checkpoint -> torch .pth, so 2.1's evaluator can score a model
# trained by this engine:  python 2.1/sow-math/sow_math_eval.py --weights converted.pth
#
#   python3 tools/sowc2pt.py out/ckpt_last.pt out/sow-2.2.pth [--cfg]
#
# The 6 backbone matrices per block are stored as fp32 MASTER weights (the ternary codes
# are recomputed in the forward), exactly like 2.1, so `load_any` reports
# already_ternary=False and sow_math_eval.py re-runs weight_quant on them — which is the
# behaviour we want. No --bitnet flag needed.
#
# A checkpoint trained through a vocab map is only half a model without it: the weights answer to
# compact ids, and 2.1's tokenizer emits the raw ones. So the map travels with the weights (see
# ship_vocab_map below) — resolve_vocab_map(weights_path=...) finds it as `vocab_map.npz` beside the
# .pth, the same convention 2.1's own trainer uses.
import sys, struct, argparse, hashlib, os, shutil
import numpy as np
import torch

MAGIC = b"SOWC"
MAP_FILENAME = "vocab_map.npz"          # 2.1's sow_math_vocab.MAP_FILENAME, same name same place


def read_vmap(path):
    """<ckpt>.vmap — the record the engine writes beside every checkpoint it saves through a map
    (src/vocab.cu save_vocab_record). Absent means the run trained the ids as stored: {} then."""
    if not os.path.isfile(path):
        return {}
    rec = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            rec[k] = v
    return rec


def ship_vocab_map(ckpt, out_path, explicit=""):
    """Copy the map this checkpoint was trained through next to the .pth, under the name the
    evaluator looks for. Returns the path shipped, or "" when there was no map to ship.

    The sha1 is the reason this is not a plain copy: `map=` in the record is the path the TRAINING
    process read, and a converting machine has its own candidates (beside the checkpoint, in a
    local 2.1 checkout). Any of them is fine as long as it is the same bytes — a map that renumbers
    differently would hand the evaluator a tokenisation the weights were never trained on, and the
    score would look like a bad model rather than like a mismatched table."""
    rec = read_vmap(ckpt + ".vmap")
    if not rec:
        return ""
    want = rec.get("sha1", "")
    cands = ([explicit] if explicit else []) + [os.path.join(os.path.dirname(os.path.abspath(ckpt)),
                                                             MAP_FILENAME), rec.get("map", ""),
             os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "..", "..", "2.1", "sow-math", "data_pkg", MAP_FILENAME))]
    for c in cands:
        if not c or not os.path.isfile(c):
            continue
        got = hashlib.sha1(open(c, "rb").read()).hexdigest()
        if want and got != want:
            print(f"[vmap] {c} is sha1 {got[:12]} but this checkpoint trained through {want[:12]}"
                  f" — trying the next candidate", flush=True)
            continue
        dst = os.path.join(os.path.dirname(os.path.abspath(out_path)) or ".", MAP_FILENAME)
        if os.path.abspath(c) != os.path.abspath(dst):
            shutil.copyfile(c, dst)
        print(f"[vmap] {c} -> {dst}  (mode={rec.get('mode')} V={rec.get('vocab_size')} "
              f"distinct={rec.get('distinct')} sha1={got[:12]})", flush=True)
        return dst
    sys.exit(f"[vmap] {ckpt}.vmap names map={rec.get('map')!r} (sha1 {want[:12]}) and none of the"
             f" candidates is those bytes: the evaluator would score raw tokenizer ids against a"
             f" {rec.get('vocab_size')}-row embedding. Pass --vocab-map <the map that trained it>.")


def read_sowc(path):
    """Returns (header, weights{name:tensor}, opt{name:(m,v)} or None)."""
    out, opt = {}, None
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            sys.exit(f"{path}: not a SOWC checkpoint (no \"SOWC\" magic)")
        ver, step, toks = struct.unpack("<iqq", f.read(20))
        cfg = struct.unpack("<8i", f.read(32))
        # order is the one save_checkpoint writes: L, D, head_size, V, ctx, chunk, ffn, bitnet
        (n_layer, n_embd, head_size, vocab, ctx, chunk, ffn_ratio, bitnet) = cfg
        hdr = dict(ver=ver, step=step, tokens=toks, n_layer=n_layer, n_embd=n_embd,
                   head_size=head_size, vocab=vocab, ctx=ctx, chunk=chunk,
                   ffn_ratio=ffn_ratio, bitnet=bool(bitnet))
        def leaf():
            nl = struct.unpack("<i", f.read(4))[0]
            name = f.read(nl).decode()
            nd = struct.unpack("<i", f.read(4))[0]
            shp = struct.unpack("<%dq" % nd, f.read(8 * nd))
            n = int(np.prod(shp))
            # bytearray, not bytes: np.frombuffer over an immutable buffer yields a read-only
            # tensor, and torch.save of one warns.
            a = np.frombuffer(bytearray(f.read(4 * n)), dtype=np.float32).reshape(shp)
            return name, torch.from_numpy(np.ascontiguousarray(a))
        for _ in range(struct.unpack("<i", f.read(4))[0]):
            k, v = leaf(); out[k] = v
        has = struct.unpack("<i", f.read(4))[0] if ver >= 2 else 0
        if has:
            adam_t = struct.unpack("<q", f.read(8))[0]
            hdr["adam_step"] = adam_t
            opt = {}
            for _ in range(struct.unpack("<i", f.read(4))[0]):
                k, m = leaf(); _, v = leaf()
                opt.setdefault(k, []).extend([m, v])
            hdr["opt_tensors"] = len(opt)
    return hdr, out, opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="2.2 SOWC checkpoint (ckpt_last.pt / sow-final.pt)")
    ap.add_argument("out", help="torch .pth to write")
    ap.add_argument("--opt", action="store_true", help="also carry the Adam moments into the dict")
    ap.add_argument("--vocab-map", default="", help="vocab_map.npz to ship with a mapped checkpoint "
                    "(default: the copy beside the checkpoint, else the path its .vmap recorded)")
    a = ap.parse_args()

    hdr, sd, opt = read_sowc(a.ckpt)
    print("[sowc] " + "  ".join(f"{k}={v}" for k, v in hdr.items()))
    print(f"[sowc] {len(sd)} tensors, "
          f"{sum(int(np.prod(t.shape)) for t in sd.values()):,} params")
    obj = {"model": sd}
    if a.opt:
        if not opt:
            sys.exit(f"{a.ckpt}: no optimizer section (save it with save_every>0 during the run)")
        obj["opt"] = {k: v for k, v in opt.items()}
    # cfg travels too: sow_math_eval.py can rebuild the model from the shapes alone, but
    # a human reading the file should not have to guess what trained it.
    obj["cfg"] = {k: hdr[k] for k in ("n_layer", "n_embd", "vocab", "ctx", "chunk",
                                      "ffn_ratio", "head_size", "bitnet")}
    # The map goes first, so a refusal leaves NO artifact: a .pth without its map looks perfectly
    # usable — resolve_vocab_map finds nothing beside it, the evaluator tokenises raw, and the score
    # that comes back is a wrong answer about a model that was never asked.
    ship_vocab_map(a.ckpt, a.out, a.vocab_map)
    torch.save(obj, a.out)
    print(f"[saved] {a.out}  (keys: {', '.join(obj)})")


if __name__ == "__main__":
    main()
