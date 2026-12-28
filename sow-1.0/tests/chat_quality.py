#!/usr/bin/env python3
"""Multi-turn conversation test against a real sow-ternary checkpoint.

tests/smoke.py is the CI gate: no network, no weights, and it says nothing about whether
the thing the relay spent 600k steps training can actually hold a conversation. This is
the other half, and it needs the 764 MB that the relay repo holds. `make test` fetches
that file and runs this.

Every turn goes through Chat -- the same class the interactive terminal drives -- so the
parts that are easy to break without noticing (the stop-string rollback, the incremental
UTF-8 decoder, the recurrent state surviving a turn boundary) are exercised here rather
than only under a human's fingers.

Two kinds of result come out, and they are deliberately kept apart:

  Mechanical checks decide the exit code. An empty reply, a U+FFFD, a reply still
  carrying the "User:" the stop string was supposed to cut, a prefill that grows with the
  turn number -- none of these depend on how well the checkpoint was trained. They are
  bugs in the chat path, and that is what a non-zero exit should mean.

  Quality numbers are printed and never asserted. Repetition, how often a reply stops by
  itself instead of running into max_tokens, whether <think> gets closed, whether the
  model still knows a name from three turns ago: all of these move with every checkpoint
  the relay pushes. A threshold on them would be a number somebody has to keep
  re-tuning. Read them against the previous run instead.

The conversations are scripted rather than random so that two checkpoints can be compared
on the same words, and sampling defaults to greedy for the same reason.
"""
import os
import re
import sys
import time
import argparse

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engines", "sow_ternary")
sys.path.insert(0, ENGINE)

from sow_ternary_chat_session import Chat, resolve_weights        # noqa: E402
from sow_ternary_infer import SowTernaryRNN, get_tokenizer          # noqa: E402
from sow_ternary_packed_io import load_any                          # noqa: E402

# Each conversation runs on ONE Chat, so every turn after the first is answered from the
# state the previous turns left behind -- that is the whole point of the recurrence, and
# the later turns are written to lean on it ("nó", "trong 3 việc đó", the name).
#
# `expect` is a soft hint: substrings that a correct answer would plausibly contain. They
# are counted and reported, never asserted. A checkpoint that misses them all is a bad
# checkpoint, not a broken one.
CONVERSATIONS = [
    ("danh tinh & tri nho", [
        {"say": "Xin chào, tôi tên là Lân."},
        {"say": "Bạn là ai và bạn làm được những gì?"},
        {"say": "Tôi vừa nói tên tôi là gì?", "expect": ["Lân"]},
    ]),
    ("kien thuc + dai tu", [
        {"say": "Giải thích ngắn gọn quang hợp là gì.",
         "expect": ["ánh sáng", "diệp lục", "CO2", "cacbonic"]},
        {"say": "Nó diễn ra ở bộ phận nào của cây?", "expect": ["lá", "lục lạp"]},
        {"say": "Viết lại câu trả lời trên trong đúng một câu."},
    ]),
    ("suy luan so hoc", [
        {"say": "Một cửa hàng bán 3 quyển vở giá 45 nghìn đồng. Hỏi 7 quyển giá bao nhiêu?",
         "expect": ["105"]},
        {"say": "Nếu được giảm 10% thì phải trả bao nhiêu?", "expect": ["94.5", "94,5"]},
    ]),
    ("lam theo chi dan", [
        {"say": "Liệt kê 3 việc cần làm khi bắt đầu học một ngôn ngữ mới."},
        {"say": "Trong 3 việc đó, việc nào quan trọng nhất? Trả lời thật ngắn."},
    ]),
]

C_DIM, C_BOLD, C_RED, C_GREEN, C_OFF = "\033[2m", "\033[1m", "\033[31m", "\033[32m", "\033[0m"


def repeat_ratio(ids, n=8):
    """Fraction of n-token windows that are duplicates of an earlier one.

    A healthy reply sits near zero. A checkpoint stuck in a phrase-level loop climbs
    towards 1.0, and it does so long before the loop is obvious in a truncated preview.
    """
    if len(ids) < 2 * n:
        return 0.0
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def answer_of(text, think):
    """The reply with the thinking block removed.

    Chat primes with '<think' and the tag is fed as part of the prompt, so `text` begins
    partway through the tag -- everything up to the closing tag is reasoning, not answer.

    When the tag never closes the answer is empty, and it has to stay empty: falling back
    to the whole reply would score the `expect` hints against the reasoning, where a
    model that talks around a question long enough hits every hint without ever answering.
    """
    cut = text.find("</think>")
    if cut >= 0:
        return text[cut + len("</think>"):].strip()
    return "" if think else text.strip()


def preview(text, width=100):
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= width else flat[:width - 1] + "…"


class Turn:
    """One question, its answer, and everything measured about it."""

    def __init__(self, convo, index, spec, reply, tok, think):
        self.convo, self.index = convo, index
        self.said = spec["say"]
        self.reply = reply
        self.answer = answer_of(reply.text, think)
        self.repeat = repeat_ratio(reply.ids)
        self.expect = spec.get("expect", [])
        self.hit = [e for e in self.expect if e.lower() in self.answer.lower()]

        # Mechanical failures: none of these can be blamed on the training. Note this
        # tests the raw reply, not the answer -- a checkpoint that runs out of tokens
        # mid-<think> produced no answer, but it produced tokens, and that is a quality
        # number below rather than a broken chat path.
        self.errors = []
        if not reply.text.strip():
            self.errors.append("model produced nothing at all")
        if "�" in reply.text:
            self.errors.append("U+FFFD in the reply — the incremental decoder dropped bytes")
        for leak in ("User:", "Human:", "Assistant:"):
            if leak in reply.text:
                self.errors.append(f"reply carries {leak!r} — the stop string did not cut")
                break
        # The recurrence means only the new turn is fed. If a later turn ever re-prefills
        # the transcript, this is where it shows: the cost per turn stops being flat.
        budget = len(tok.encode(self.said)) + 16
        if reply.prompt_tokens > budget:
            self.errors.append(f"prefill {reply.prompt_tokens} tok > {budget} — "
                               "the whole history is being re-fed")


def run_conversation(name, spec, model, tok, args, out):
    print(f"\n{C_BOLD}=== {name}{C_OFF}  ({len(spec)} lượt trên cùng một state)")
    chat = Chat(model, tok, args, color=args.color)
    for i, turn_spec in enumerate(spec, 1):
        print(f"{C_BOLD}you>{C_OFF} {turn_spec['say']}")
        reply = chat.turn(turn_spec["say"])
        turn = Turn(name, i, turn_spec, reply, tok, args.think)
        for e in turn.errors:
            print(f"  {C_RED}FAIL{C_OFF} {e}")
        out.append(turn)


def report(turns, elapsed):
    print(f"\n{C_BOLD}=== từng lượt{C_OFF}")
    print(f"  {'hội thoại':<22} {'#':>2} {'prefill':>7} {'gen':>5} {'think':>6} "
          f"{'tok/s':>6} {'lặp':>5} {'dừng':<14} {'khớp':<6} trả lời")
    for t in turns:
        hits = f"{len(t.hit)}/{len(t.expect)}" if t.expect else "-"
        think = str(t.reply.think_tokens) if t.reply.think_tokens is not None else "hở"
        answer = preview(t.answer, 56) or f"{C_DIM}(chưa ra khỏi <think>){C_OFF}"
        print(f"  {t.convo:<22} {t.index:>2} {t.reply.prompt_tokens:>7} "
              f"{len(t.reply.ids):>5} {think:>6} {t.reply.tok_per_s:>6.1f} "
              f"{t.repeat:>5.2f} {t.reply.stop_reason:<14} {hits:<6} {answer}")

    n = len(turns)
    self_stop = sum(1 for t in turns if t.reply.stop_reason != "max_tokens")
    closed = sum(1 for t in turns if t.reply.think_tokens is not None)
    gen = sum(len(t.reply.ids) for t in turns)
    expect_total = sum(len(t.expect) for t in turns)
    expect_hit = sum(len(t.hit) for t in turns)
    answered = sum(1 for t in turns if t.answer)
    worst = max(turns, key=lambda t: t.repeat)

    print(f"\n{C_BOLD}=== chất lượng{C_OFF}  (chỉ để đọc, không quyết định pass/fail)")
    print(f"  tự dừng           {self_stop}/{n} lượt "
          f"({'stop string hoặc EOD' if self_stop else 'không lượt nào — luôn chạm max-tokens'})")
    print(f"  đóng </think>     {closed}/{n} lượt"
          f"{'' if closed == n else ' — lượt còn lại hết token khi vẫn đang nghĩ'}")
    print(f"  có câu trả lời    {answered}/{n} lượt")
    print(f"  lặp 8-gram        trung bình {sum(t.repeat for t in turns)/n:.2f}, "
          f"tệ nhất {worst.repeat:.2f} ({worst.convo} #{worst.index})")
    print(f"  khớp gợi ý        {expect_hit}/{expect_total}")
    print(f"  thông lượng       {gen} token trong {elapsed:.0f}s "
          f"({gen/elapsed:.1f} tok/s cả phiên)")

    failed = [t for t in turns if t.errors]
    print(f"\n{C_BOLD}=== kiểm tra cơ học{C_OFF}")
    if not failed:
        print(f"  {C_GREEN}ok{C_OFF}    {n}/{n} lượt sạch")
        return 0
    for t in failed:
        for e in t.errors:
            print(f"  {C_RED}FAIL{C_OFF}  {t.convo} #{t.index}: {e}")
    print(f"\n{C_RED}{len(failed)}/{n} lượt hỏng{C_OFF}")
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", default=None,
                    help="checkpoint; falls back to $SOW_WEIGHTS then the HF cache")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-tokens", type=int, default=1200,
                    help="a thinking reply runs ~1000 tokens; cutting it short measures "
                         "the reasoning and never the answer")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy, so two checkpoints answer the same words the same way")
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--think", dest="think", action="store_true", default=True)
    ap.add_argument("--no-think", dest="think", action="store_false")
    ap.add_argument("--no-bitnet", dest="bitnet", action="store_false", default=True)
    ap.add_argument("--fp32-eval", action="store_true")
    ap.add_argument("--no-color", dest="color", action="store_false", default=True)
    ap.add_argument("--only", default=None,
                    help="run just the conversations whose name contains this")
    a = ap.parse_args()
    a.color = a.color and sys.stdout.isatty()

    torch.manual_seed(a.seed)
    weights = resolve_weights(a.weights)
    print(f"[load] {weights}")
    t0 = time.time()
    sd, already_ternary = load_any(weights)
    model = SowTernaryRNN(sd, a.device, bitnet=a.bitnet, fp32_eval=a.fp32_eval,
                          already_ternary=already_ternary)
    tok = get_tokenizer()
    nparams = sum(v.numel() for v in sd.values())
    print(f"[ready] {nparams/1e6:.1f}M params | {model.n_layer}L d{model.n_embd} "
          f"{model.n_head}h | vocab {model.vocab_size} | {a.device} | {time.time()-t0:.1f}s")
    print(f"[sampler] temp={a.temperature} top_p={a.top_p} rep={a.rep_penalty} "
          f"max_tokens={a.max_tokens} think={a.think}")

    plan = [(n, s) for n, s in CONVERSATIONS if not a.only or a.only.lower() in n.lower()]
    if not plan:
        sys.exit(f"--only {a.only!r} matched no conversation")

    turns = []
    t0 = time.time()
    for name, spec in plan:
        run_conversation(name, spec, model, tok, a, turns)
    return report(turns, time.time() - t0)


if __name__ == "__main__":
    sys.exit(main())
