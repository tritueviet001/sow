#!/usr/bin/env python3
"""Chat prompt for sow-ternary, on top of sow_ternary_infer's RNN mode.

Every prompt is its own conversation: the recurrent state is built fresh for each one
and dropped when the reply ends, so nothing from an earlier prompt can reach the model.
That is also how it was trained — the SFT template is one exchange per document,
"User: {prompt}\n\nAssistant: {body}\n\n" then token 0 (end-of-doc) — and it stops the
model from re-answering the previous question, which is what carrying the state over did.

The model itself loads once and stays resident, so asking again costs only the prompt.

  /think   toggle think mode on/off
  /exit    quit (Ctrl-D does the same)
"""
import os, sys, argparse, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sow_ternary_infer import SowTernaryRNN, get_tokenizer, sample


STOP = "\n\nUser:"   # the model opening another turn = its reply is over


class Chat:
    """A resident model that answers one self-contained prompt at a time."""

    def __init__(self, model, tok, device):
        self.model = model
        self.tok = tok
        self.device = device

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def say(self, user, max_tokens=900, temperature=0.7, top_p=0.9, stream=True, think=False):
        # Left to itself the model answers straight, or reaches for <tool_call>. Opening
        # the block for it is what puts it in the reasoning style it was SFT'd on. The tag
        # is left unclosed — "<think" without the ">" — so the model writes the rest of it
        # and stays on its own tokenisation of the block.
        opener = " <think" if think else ""
        state = self.model.new_state()   # a fresh conversation, every time
        ids = self.tok.encode(f"User: {user}\n\nAssistant:{opener}")
        logits = None
        self._sync(); t0 = time.time()
        for t in ids:
            logits, state = self.model.forward(t, state)
        self._sync(); prefill_dt = time.time() - t0
        if stream and think:
            sys.stdout.write("<think")

        out_ids, buf, text, shown = [], b"", "", 0
        self._sync(); t0 = time.time()
        for _ in range(max_tokens):
            nxt = sample(logits, temperature, top_p)
            if nxt == 0:  # end-of-doc: the model considers the reply finished
                break
            out_ids.append(nxt)
            buf += self.tok.decodeBytes([nxt])
            logits, state = self.model.forward(nxt, state)
            # Hold partial UTF-8 (Vietnamese is multi-byte) until it decodes.
            try:
                text += buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            buf = b""
            # Token 0 rarely arrives within the budget; left alone the model just carries
            # the document on and writes the next turn itself.
            if text.endswith(STOP):
                text = text[:-len(STOP)]
                break
            if stream:
                # Keep back any tail that could still turn into STOP, so a half-written
                # "\n\nUser:" is never printed before it can be recognised.
                hold = max([k for k in range(len(STOP)) if text.endswith(STOP[:k])] or [0])
                sys.stdout.write(text[shown:len(text) - hold])
                sys.stdout.flush()
                shown = len(text) - hold
        self._sync(); gen_dt = time.time() - t0

        return {
            "completion": text,
            "in_tokens": len(ids),
            "gen_tokens": len(out_ids),
            "prefill_tok_per_s": len(ids) / prefill_dt if prefill_dt > 0 else 0,
            "gen_tok_per_s": len(out_ids) / gen_dt if gen_dt > 0 else 0,
            "gen_seconds": gen_dt,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "kernel_out_arith", "sow-ternary-final.pth"))
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--think", action=argparse.BooleanOptionalAction, default=False,
                    help="open a <think block for the model, so it reasons before answering")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--no-bitnet", dest="bitnet", action="store_false", help="checkpoint is plain fp32 (no ternary)")
    ap.add_argument("--fp32-eval", action="store_true", help="run master weights without fake-quant")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quiet", action="store_true", help="hide the per-turn tokens/second line")
    args = ap.parse_args()

    print(f"[load] {args.weights} on {args.device}")
    from sow_ternary_packed_io import load_any
    sd, already_ternary = load_any(args.weights)
    model = SowTernaryRNN(sd, args.device, bitnet=args.bitnet, fp32_eval=args.fp32_eval,
                          already_ternary=already_ternary)
    chat = Chat(model, get_tokenizer(), args.device)
    think = args.think
    print(f"[chat] think {'on' if think else 'off'} | each prompt is its own conversation"
          " | /think, /exit  (Ctrl-D to quit)")

    while True:
        try:
            user = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/think":
            think = not think
            print(f"[chat] think mode {'on' if think else 'off'}")
            continue

        print("\nAssistant:", end=" ", flush=True)
        try:
            r = chat.say(user, max_tokens=args.max_tokens, temperature=args.temperature,
                         top_p=args.top_p, think=think)
        except KeyboardInterrupt:
            print("\n[chat] interrupted")
            continue
        if not args.quiet:
            print(f"\n[{r['gen_tokens']} tok in {r['gen_seconds']:.1f}s @ "
                  f"{r['gen_tok_per_s']:.1f} tok/s | prompt {r['in_tokens']} tok]")


if __name__ == "__main__":
    main()
