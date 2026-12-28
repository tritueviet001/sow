#!/usr/bin/env python3
"""Multi-turn terminal chat against a sow-ternary checkpoint, streaming token by token.

The sibling sow_ternary_chat.py answers one self-contained prompt at a time and drops the
state after each, which is what the SFT template (one exchange per document) was trained
for. This module is the other trade: it *keeps* the state, so the model holds the thread
of a conversation and can be asked a follow-up. Both are kept because they fail in
opposite ways — the one-shot script cannot follow up, and a carried state can leak the
previous answer into the next one.

Wraps the same `SowTernaryRNN` that sow_ternary_infer.py runs — the ternarized backbone
plus int8 activations, so what you talk to is the deployed model and not the fp32 master
weights. Two things make a chat different from the one-shot inference script:

  * The recurrent state is *kept* between turns. An RNN carries the whole conversation in
    a fixed-size state, so turn 20 costs exactly what turn 1 did — there is no growing
    context to re-prefill. Only the new "User: ...\n\nAssistant:" line is fed each turn.
  * Generation has to be stopped by a stop string, not just by the end-of-document token.
    The SFT checkpoints reliably keep going after answering and hallucinate the next
    "User:" turn themselves, so waiting for token 0 means waiting for max_tokens.

Thinking mode primes the reply with `<think` (no closing `>`) and lets the model produce
the rest. The tokenizer has no special token for the tag — it is the ordinary BPE pair
`' <'` + `'think'` — so priming up to `'think'` is what the training data actually looks
like at that position.

Usage:
    python sow_ternary_chat_session.py                      # finds the checkpoint in the HF cache
    python sow_ternary_chat_session.py --weights ckpt.pt --temperature 0.3 --rep-penalty 1.15
Type /help at the prompt for the in-chat commands.
"""
import os
import sys
import glob
import time
import codecs
import argparse
from collections import namedtuple

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sow_ternary_infer import SowTernaryRNN, get_tokenizer, sample   # noqa: E402
from sow_ternary_packed_io import load_any                           # noqa: E402

# Where a reply is cut off. The model was trained on documents that chain turns together,
# so left alone it answers and then writes the user's next question too.
STOP_STRINGS = ("\nUser:", "\nHuman:")

HF_CACHE_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/models--*sow-ternary*/snapshots/*/*.pt*")

C_DIM, C_BOLD, C_CYAN, C_YELLOW, C_OFF = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"

# What Chat.turn hands back. The prompt loop ignores it -- it is there for a caller that
# drives the conversation from a script instead of a keyboard, which is what
# tests/chat_quality.py does: it needs the reply as a string to measure, not just as
# something that scrolled past on stdout.
Reply = namedtuple("Reply", "text ids prompt_tokens stop_reason think_tokens "
                            "prefill_s decode_s tok_per_s")


def resolve_weights(explicit):
    """--weights, else $SOW_WEIGHTS, else whatever sow-ternary checkpoint the HF cache holds.

    The relay repo ships two files — a *-final.pth of bare weights and a ckpt_latest.pt
    that also carries the optimizer state — and the smaller one is the better default:
    same 191M weights, a third of the file, and no 1.5 GB of Adam moments to read past.
    """
    if explicit:
        return explicit
    if os.environ.get("SOW_WEIGHTS"):
        return os.environ["SOW_WEIGHTS"]
    found = glob.glob(HF_CACHE_GLOB)
    if not found:
        sys.exit("no checkpoint found: pass --weights or set SOW_WEIGHTS")
    found.sort(key=lambda p: (not p.endswith(".pth"), os.path.getsize(p)))
    return found[0]


def clone_state(state):
    return [[t.clone() for t in layer] for layer in state]


def _stop_prefixes():
    """Every nonempty proper prefix of every stop string, longest first."""
    out = set()
    for s in STOP_STRINGS:
        for k in range(1, len(s)):
            out.add(s[:k])
    return sorted(out, key=len, reverse=True)


_PREFIXES = _stop_prefixes()


def ends_partial(text):
    return any(text.endswith(p) for p in _PREFIXES)


def has_stop(text):
    return any(text.endswith(s) for s in STOP_STRINGS)


def apply_rep_penalty(logits, recent, penalty):
    """Divide down the logits of tokens seen recently in this reply.

    Not part of the trained sampler — it is here because a half-trained checkpoint falls
    into "hoàng tử là hoàng tử là hoàng tử" loops that no temperature setting escapes.
    Default 1.0 leaves the model's own distribution untouched.
    """
    if penalty == 1.0 or not recent:
        return logits
    idx = torch.tensor(sorted(set(recent)), dtype=torch.long)
    out = logits.clone()
    picked = out[idx]
    out[idx] = torch.where(picked > 0, picked / penalty, picked * penalty)
    return out


class Chat:
    def __init__(self, model, tok, args, color=True):
        self.model, self.tok, self.a = model, tok, args
        self.c = (lambda s: s) if color else (lambda s: "")
        self.state = model.new_state()
        self.turns = 0
        self.fresh = True          # nothing fed yet, so no "\n\n" separator is due

    def paint(self, code):
        sys.stdout.write(self.c(code))

    def reset(self):
        self.state = self.model.new_state()
        self.turns, self.fresh = 0, True

    def _feed(self, text):
        """Push a string through the recurrence, returning the logits after its last token."""
        ids = self.tok.encode(text)
        logits = None
        for t in ids:
            logits, self.state = self.model.forward(t, self.state)
        return logits, len(ids)

    @torch.no_grad()
    def turn(self, user_text):
        a = self.a
        head = "" if self.fresh else "\n\n"
        head += f"User: {user_text}\n\nAssistant:"
        if a.think:
            head += " <think"                      # the model writes the '>' itself
        t0 = time.time()
        logits, n_prompt = self._feed(head)
        t_prefill = time.time() - t0
        self.fresh = False

        dec = codecs.getincrementaldecoder("utf-8")()
        text, hold, gen = "", "", []
        clean = None            # (state, len(text)) from just before a partial stop match
        closed_think = not a.think
        think_tokens = None
        stop_reason = "max_tokens"

        if a.think:
            sys.stdout.write(self.c(C_DIM) + "<think")
            sys.stdout.flush()

        t1 = time.time()
        try:
            for _ in range(a.max_tokens):
                nxt = sample(apply_rep_penalty(logits, gen[-256:], a.rep_penalty),
                             a.temperature, a.top_p)
                if nxt == 0:
                    stop_reason = "end-of-document"
                    break
                chunk = dec.decode(self.tok.idx2token[nxt])
                # Snapshot before forwarding: if these tokens turn out to be the start of
                # a stop string, the state has to go back to before the model began it,
                # or the next turn inherits half a "User:" it never got to finish.
                if clean is None and ends_partial(text + chunk):
                    clean = (clone_state(self.state), len(text))
                logits, self.state = self.model.forward(nxt, self.state)
                gen.append(nxt)
                text += chunk
                hold += chunk

                if has_stop(text):
                    stop_reason = "stop string"
                    if clean is not None:
                        self.state, cut = clean[0], clean[1]
                        text = text[:cut]
                    hold = ""                     # never shown: it is the stop string
                    break
                if not ends_partial(text):
                    if not closed_think and "</think>" in text:
                        closed_think = True
                        think_tokens = len(gen)
                        # Undim right after the tag, not after the whole held chunk, or
                        # the first words of the answer come out greyed like the think.
                        cut = hold.find("</think>")
                        if cut < 0:
                            sys.stdout.write(hold + self.c(C_OFF))
                        else:
                            cut += len("</think>")
                            sys.stdout.write(hold[:cut] + self.c(C_OFF) + hold[cut:])
                    else:
                        sys.stdout.write(hold)
                    hold = ""
                    sys.stdout.flush()
        except KeyboardInterrupt:
            stop_reason = "interrupted"
        t_decode = time.time() - t1

        sys.stdout.write(hold + self.c(C_OFF) + "\n")
        self.turns += 1
        rate = len(gen) / t_decode if t_decode > 0 else 0
        note = f"{len(gen)} tok @ {rate:.1f} tok/s | prompt {n_prompt} tok in {t_prefill:.1f}s"
        note += f" | {stop_reason}"
        if a.think:
            note += f" | think {think_tokens} tok" if think_tokens else " | </think> never closed"
        print(self.c(C_DIM) + f"[{note}]" + self.c(C_OFF))
        return Reply(text=text, ids=gen, prompt_tokens=n_prompt, stop_reason=stop_reason,
                     think_tokens=think_tokens, prefill_s=t_prefill, decode_s=t_decode,
                     tok_per_s=rate)


HELP = """commands:
  /reset            forget the conversation (new recurrent state)
  /think [on|off]   prime replies with <think>
  /temp N           sampling temperature (0 = greedy)
  /top-p N          nucleus cutoff
  /max N            max tokens per reply
  /rep N            repetition penalty over the last 256 tokens (1.0 = off)
  /stats            model and sampler settings
  /help  /quit"""


def main():
    ap = argparse.ArgumentParser(description="terminal chat with a sow-ternary checkpoint")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.0,
                    help="damp recently used tokens; try 1.1-1.2 when replies loop")
    ap.add_argument("--think", dest="think", action="store_true", default=True)
    ap.add_argument("--no-think", dest="think", action="store_false")
    ap.add_argument("--no-bitnet", dest="bitnet", action="store_false", default=True)
    ap.add_argument("--fp32-eval", action="store_true")
    ap.add_argument("--no-color", dest="color", action="store_false", default=True)
    a = ap.parse_args()

    weights = resolve_weights(a.weights)
    color = a.color and sys.stdout.isatty()
    print(f"[load] {weights}")
    t0 = time.time()
    sd, already_ternary = load_any(weights)
    model = SowTernaryRNN(sd, a.device, bitnet=a.bitnet, fp32_eval=a.fp32_eval,
                          already_ternary=already_ternary)
    tok = get_tokenizer()
    nparams = sum(v.numel() for v in sd.values())
    print(f"[ready] {nparams/1e6:.1f}M params | {model.n_layer}L d{model.n_embd} "
          f"{model.n_head}h | vocab {model.vocab_size} | {a.device} | {time.time()-t0:.1f}s")
    print("/help for commands, /quit to leave, Ctrl-C to cut a reply short\n")

    try:
        import readline            # noqa: F401  — arrow keys and history at the prompt
    except ImportError:
        pass

    chat = Chat(model, tok, a, color=color)
    paint = (lambda s: s) if color else (lambda s: "")

    while True:
        try:
            line = input(paint(C_BOLD + C_CYAN) + "you> " + paint(C_OFF)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            arg = arg.strip()
            if cmd in ("quit", "q", "exit"):
                break
            elif cmd == "help":
                print(HELP)
            elif cmd == "reset":
                chat.reset()
                print(paint(C_DIM) + "[state cleared]" + paint(C_OFF))
            elif cmd == "think":
                a.think = arg != "off" if arg else not a.think
                print(paint(C_DIM) + f"[think {'on' if a.think else 'off'}]" + paint(C_OFF))
            elif cmd in ("temp", "top-p", "max", "rep"):
                try:
                    if cmd == "temp":
                        a.temperature = float(arg)
                    elif cmd == "top-p":
                        a.top_p = float(arg)
                    elif cmd == "max":
                        a.max_tokens = int(arg)
                    else:
                        a.rep_penalty = float(arg)
                except ValueError:
                    print(f"usage: /{cmd} <number>")
                    continue
                print(paint(C_DIM) + f"[{cmd} = {arg}]" + paint(C_OFF))
            elif cmd == "stats":
                print(f"weights   {weights}\n"
                      f"arch      {nparams/1e6:.1f}M params, {model.n_layer}L "
                      f"d{model.n_embd} {model.n_head}h, vocab {model.vocab_size}\n"
                      f"quant     bitnet={a.bitnet} fp32_eval={a.fp32_eval} "
                      f"already_ternary={already_ternary}\n"
                      f"sampler   temp={a.temperature} top_p={a.top_p} "
                      f"rep={a.rep_penalty} max_tokens={a.max_tokens} think={a.think}\n"
                      f"session   {chat.turns} turns on one state")
            else:
                print(f"unknown command /{cmd} — try /help")
            continue

        chat.turn(line)


if __name__ == "__main__":
    main()
