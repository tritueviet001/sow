#!/usr/bin/env python3
"""Exact-match eval for the dense sow-math model trained by sow_math_train.py.

Loss is a bad metric for this task (most entropy sits in the question, not the
answer), so score the way the data author's Test.ipynb does: greedy-decode the
Assistant part and compare it verbatim with the reference.

Each test line is  {"text": "User: <q>\n\nAssistant: <answer>"}  — we split on the
"\n\nAssistant:" marker, feed the prompt half, and generate until token 0.

Extra vs sow-ternary/sow_ternary_eval.py: the score is also split by whether the question's
operands fall inside the training space. ADD_base_8M covers every (a,b) in
[-999,999]^2 for + and -, but 76.4% of ADD_base_test's 500 questions use an operand
outside that range (up to +-1998), so the aggregate number mixes recall of seen facts
with extrapolation to unseen magnitudes. --no-split-range turns the breakdown off.

  python3 sow_math_eval.py --weights kernel_out_math/sow-math-final.pth \
      --test eval_data/ADD_base_test.jsonl --limit 500
  python3 sow_math_eval.py ... --test eval_data/ADD_en_base_test.jsonl   # word-form transfer probe
  python3 sow_math_eval.py ... --bitnet    # post-hoc ternary probe on a dense checkpoint
"""
import os, sys, json, re, time, argparse
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sow_math_infer import SowMathRNN, get_tokenizer
from sow_math_packed_io import load_any
from sow_math_vocab import resolve_vocab_map

MARK = "\n\nAssistant:"
STOP_SUFFIXES = ("\n\nUser:", "\n\nUser", "\nUser:")

# ADD_base_8M enumerates every (a, b) in [-TRAIN_MAX, TRAIN_MAX]^2 for both + and -
TRAIN_MAX = 999
DIGIT_Q = re.compile(r"User: (-?\d+) ([+-]) (-?\d+) = \?")


def in_train_range(ctx):
    """True/False for a plain-digit question, None when the operands can't be parsed
    (e.g. the English-word test set) — those cases are reported as 'unparsed'."""
    m = DIGIT_Q.search(ctx)
    if not m:
        return None
    return abs(int(m.group(1))) <= TRAIN_MAX and abs(int(m.group(3))) <= TRAIN_MAX


def load_cases(path, limit):
    cases = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            text = json.loads(ln)["text"]
            i = text.find(MARK)
            if i < 0:
                continue
            cases.append((text[: i + len(MARK)], text[i + len(MARK):].strip()))
            if limit and len(cases) >= limit:
                break
    return cases


def greedy(model, tok, ctx, max_tokens):
    state = model.new_state()
    logits = None
    for t in tok.encode(ctx):
        logits, state = model.forward(t, state)
    out_ids = []
    for _ in range(max_tokens):
        nxt = model.decode_id(int(torch.argmax(logits.float())))
        if nxt == 0:
            break
        out_ids.append(nxt)
        text = tok.decode(out_ids)
        hit = next((s for s in STOP_SUFFIXES if text.endswith(s)), None)
        if hit:
            return text[: -len(hit)].strip(), len(out_ids)
        logits, state = model.forward(nxt, state)
    return tok.decode(out_ids).strip(), len(out_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "kernel_out_math", "sow-math-final.pth"))
    ap.add_argument("--test", default=os.path.join(HERE, "eval_data", "ADD_en_base_test.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="0 = whole file")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--bitnet", action="store_true", help="post-hoc ternary probe (dense trainer: OFF by default)")
    ap.add_argument("--fp32-eval", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--vocab-map", default="",
                    help="vocab_map.npz for a compact-trained checkpoint (default: the copy next to "
                         "the weights, else data_pkg/)")
    ap.add_argument("--show", type=int, default=10, help="print this many wrong cases")
    ap.add_argument("--out", default=None, help="write per-case results as json")
    ap.add_argument("--no-split-range", dest="split_range", action="store_false",
                    help="don't break the score down by in-/out-of-training-range operands")
    args = ap.parse_args()

    cases = load_cases(args.test, args.limit)
    print(f"[load] {args.weights} on {args.device} | {len(cases)} cases from {os.path.basename(args.test)}")
    sd, already_ternary = load_any(args.weights)
    vmap = resolve_vocab_map(args.weights, args.vocab_map,
                             want_vocab=int(sd["emb.weight"].shape[0]))
    model = SowMathRNN(sd, args.device, bitnet=args.bitnet, fp32_eval=args.fp32_eval,
                            already_ternary=already_ternary, vocab_map=vmap)
    tok = get_tokenizer()

    rows, ok, gen_tok = [], 0, 0
    t0 = time.time()
    for i, (ctx, ref) in enumerate(cases, 1):
        pred, n = greedy(model, tok, ctx, args.max_tokens)
        gen_tok += n
        hit = pred == ref
        ok += hit
        rows.append({"ctx": ctx, "ref": ref, "pred": pred, "ok": hit,
                     "in_range": in_train_range(ctx)})
        if i % 50 == 0 or i == len(cases):
            print(f"  {i}/{len(cases)}  exact={ok}/{i} ({ok/i:.1%})  {time.time()-t0:.0f}s", flush=True)

    dt = time.time() - t0
    print(f"\n=== exact-match {ok}/{len(cases)} = {ok/len(cases):.2%} "
          f"| {gen_tok} gen tok in {dt:.0f}s ({gen_tok/dt:.1f} tok/s)")

    if args.split_range:
        buckets = [(f"operands within +-{TRAIN_MAX} (seen in ADD_base_8M)", True),
                   (f"operand beyond +-{TRAIN_MAX} (extrapolation)", False),
                   ("operands unparsed (word-form questions)", None)]
        for label, want in buckets:
            sel = [r for r in rows if r["in_range"] is want]
            if sel:
                hits = sum(r["ok"] for r in sel)
                print(f"===   {label}: {hits}/{len(sel)} = {hits/len(sel):.2%}")

    wrong = [r for r in rows if not r["ok"]]
    for r in wrong[: args.show]:
        q = r["ctx"].split("User: ", 1)[-1].replace(MARK, "").strip()
        print(f"  ✗ {q!r}  ref={r['ref']!r}  pred={r['pred']!r}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"weights": os.path.basename(args.weights), "test": args.test,
                       "bitnet": args.bitnet, "fp32_eval": args.fp32_eval,
                       "n": len(cases), "exact": ok, "acc": ok / len(cases),
                       "rows": rows}, f, ensure_ascii=False, indent=2)
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
