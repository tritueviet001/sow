#!/usr/bin/env python3
"""Interactive streaming REPL to test the dense sow-math model from sow_math_train.py.

Uses the RNN-mode model from sow_math_infer.py (no CUDA kernel — runs on any GPU/CPU).
This trainer is DENSE fp32, so weights run as-is; --bitnet opts into a post-hoc
ternary probe of a dense checkpoint. Adds:
  * token-by-token STREAMING output
  * an interactive prompt loop with /commands
  * optional multi-turn chat (--chat) that keeps the RNN state across turns
  * repetition penalty (presence + frequency) — OFF by default; turn it on for an
    undertrained ternary model that otherwise falls into loops

Sampling defaults match sow_math_infer.py exactly (temperature=1.0, top_p=0.9, no
repetition penalty), so the same --weights + prompt + flags give the same output
from either script. Two things to know when comparing runs:
  * --greedy is the only reproducible mode. It forces argmax AND zeroes the
    repetition penalty, matching sow_math_infer.py --temperature 0 and sow_math_eval.py.
    Plain --temperature 0 is argmax over PENALIZED logits, which diverges from
    sow_math_infer.py whenever a penalty is set.
  * at temperature > 0 output is stochastic — the same weights give different text
    run to run. Pass --seed to make a run repeatable before blaming a checkpoint.
    (sow_math_infer.py has no --seed, so cross-script parity is only exact under
    --greedy; the sampling code itself is identical.)
One intentional divergence: --raw here expands a literal "\n" to a newline, which
sow_math_infer.py --raw does not — pass real newlines if you need byte parity.

Training template (sow_math_train.py): "User: {prompt}\n\nAssistant: {body}\n\n" + tok 0.
Generation stops on token 0 (end-of-doc) or when the model opens a new "\n\nUser:" turn.

Examples:
  python3 sow_math_chat.py                                          # interactive, fresh state per prompt
  python3 sow_math_chat.py --chat                                   # multi-turn, keeps context
  python3 sow_math_chat.py --weights out/ckpt_latest.pt             # (a training checkpoint dict works too)
  python3 sow_math_chat.py --bitnet                                 # post-hoc ternary probe of a dense ckpt
  echo "12 + -34 = ?" | python3 sow_math_chat.py --once             # one-shot from stdin/pipe
  python3 sow_math_chat.py --prompt "561 - -432 = ?" --greedy       # one-shot, deterministic (no REPL)
  python3 sow_math_chat.py --raw "User: 2+2=?\n\nAssistant:" --greedy   # verbatim, no template
"""
import os, sys, argparse, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sow_math_infer import SowMathRNN, get_tokenizer
from sow_math_packed_io import load_any
from sow_math_vocab import resolve_vocab_map

STOP_SUFFIXES = ("\n\nUser:", "\n\nUser", "\nUser:")


def sample_with_penalty(logits, temperature, top_p, counts, presence, frequency):
    logits = logits.float().clone()
    if (presence or frequency) and counts:
        idx = torch.tensor(list(counts.keys()), device=logits.device, dtype=torch.long)
        cnt = torch.tensor(list(counts.values()), device=logits.device, dtype=logits.dtype)
        logits[idx] -= presence + frequency * cnt
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = F.softmax(logits / temperature, dim=-1)
    sp, si = torch.sort(probs, descending=True)
    csum = torch.cumsum(sp, dim=-1)
    cutoff = (csum >= top_p).nonzero()
    if len(cutoff) > 0:
        last = int(cutoff[0]) + 1
        sp, si = sp[:last], si[:last]
    sp = sp / sp.sum()
    idx = torch.multinomial(sp, 1)
    return int(si[idx])


def clock(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return time.time()


def tps(n, dt):
    return f"{n/dt:.1f} tok/s" if dt > 0 else "-- tok/s"


def feed(model, state, ids, logits, device):
    t0 = clock(device)
    for t in ids:
        logits, state = model.forward(t, state)
    dt = clock(device) - t0
    return logits, state, len(ids), dt


def generate(model, tok, state, logits, args, stream=True):
    counts = {}
    out_ids = []
    printed = 0
    text = ""
    t0 = clock(args.device)
    for _ in range(args.max_tokens):
        raw = sample_with_penalty(logits, args.temperature, args.top_p,
                                   counts, args.rep_presence, args.rep_frequency)
        nxt = model.decode_id(raw)          # counts/penalties index LOGITS (compact rows), while
        if nxt == 0:                        # out_ids/tok.decode want the REAL token id
            break
        out_ids.append(nxt)
        counts[raw] = counts.get(raw, 0) + 1
        text = tok.decode(out_ids)
        hit = next((s for s in STOP_SUFFIXES if text.endswith(s)), None)
        if hit:
            text = text[: -len(hit)]
            break
        if stream and len(text) > printed and not text.endswith("�"):
            sys.stdout.write(text[printed:])
            sys.stdout.flush()
            printed = len(text)
        logits, state = model.forward(nxt, state)
    if stream and len(text) > printed:
        sys.stdout.write(text[printed:])
        sys.stdout.flush()
    dt = clock(args.device) - t0
    return text.rstrip(), logits, state, len(out_ids), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "kernel_out_math", "sow-math-final.pth"))
    ap.add_argument("--max-tokens", type=int, default=300)
    # sampling defaults deliberately identical to sow_math_infer.py
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-presence", type=float, default=0.0, help="presence penalty (per used token)")
    ap.add_argument("--rep-frequency", type=float, default=0.0, help="frequency penalty (per repeat)")
    ap.add_argument("--greedy", action="store_true",
                    help="deterministic argmax with no repetition penalty "
                         "(matches sow_math_infer.py --temperature 0 and sow_math_eval.py)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed the sampler so a temperature>0 run is reproducible")
    ap.add_argument("--chat", action="store_true", help="multi-turn: keep context/state across prompts")
    ap.add_argument("--once", action="store_true", help="read one prompt from stdin, answer, exit")
    ap.add_argument("--prompt", default=None, help="answer this single prompt (wrapped in the template) and exit")
    ap.add_argument("--raw", default=None, help="feed text verbatim (no User/Assistant template) and exit")
    ap.add_argument("--bitnet", action="store_true", help="post-hoc ternary probe: fake-quantize the backbone at load (this trainer is DENSE, so OFF by default)")
    ap.add_argument("--fp32-eval", action="store_true", help="run master weights without fake-quant (compare vs ternary)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--vocab-map", default="",
                    help="vocab_map.npz for a compact-trained checkpoint (default: the copy next to "
                         "the weights, else data_pkg/)")
    args = ap.parse_args()
    args.rep_presence = args.rep_presence or 0.0
    args.rep_frequency = args.rep_frequency or 0.0
    if args.greedy:
        # true greedy: penalties would otherwise shift the argmax away from sow_math_infer.py
        args.temperature, args.rep_presence, args.rep_frequency = 0.0, 0.0, 0.0
    if args.seed is not None:
        torch.manual_seed(args.seed)

    print(f"[load] {args.weights} on {args.device} ...", flush=True)
    sd, already_ternary = load_any(args.weights)
    vmap = resolve_vocab_map(args.weights, args.vocab_map,
                             want_vocab=int(sd["emb.weight"].shape[0]))
    model = SowMathRNN(sd, args.device, bitnet=args.bitnet, fp32_eval=args.fp32_eval,
                             already_ternary=already_ternary, vocab_map=vmap)
    tok = get_tokenizer()
    mode = "greedy (deterministic)" if args.temperature <= 0 else f"temp={args.temperature} top_p={args.top_p}"
    seed = f" seed={args.seed}" if args.seed is not None else ""
    print(f"[ready] {mode}{seed} "
          f"rep(presence={args.rep_presence},freq={args.rep_frequency}) "
          f"{'multi-turn' if args.chat else 'single-turn'}")

    def new_session():
        return model.new_state(), None, False  # state, logits, primed

    def build_ctx(user, primed):
        if args.chat and primed:
            return f"\n\nUser: {user}\n\nAssistant:"
        return f"User: {user}\n\nAssistant:"

    # one-shot modes (no REPL): --raw feeds text verbatim, --prompt/--once wrap it in
    # the training template — same three entry points sow_math_infer.py offers.
    ctx = None
    if args.raw is not None:
        ctx = args.raw.replace("\\n", "\n")
    elif args.prompt is not None:
        ctx = build_ctx(args.prompt, False)
    elif args.once:
        ctx = build_ctx(sys.stdin.read().strip(), False)
    if ctx is not None:
        state, logits, _ = new_session()
        logits, state, p_n, p_dt = feed(model, state, tok.encode(ctx), logits, args.device)
        _, logits, state, g_n, g_dt = generate(model, tok, state, logits, args)
        print(f"\n[prefill {p_n} tok @ {tps(p_n, p_dt)} | gen {g_n} tok in {g_dt:.1f}s @ {tps(g_n, g_dt)}]")
        return

    print("Commands: /reset  /greedy  /temp <x>  /topp <x>  /rep <presence> <freq>  /exit\n")
    state, logits, primed = new_session()
    while True:
        try:
            user = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.startswith("/"):
            parts = user.split()
            cmd = parts[0]
            if cmd in ("/exit", "/quit", "/q"):
                break
            if cmd == "/reset":
                state, logits, primed = new_session()
                print("[state reset]")
            elif cmd == "/greedy":
                args.temperature, args.rep_presence, args.rep_frequency = 0.0, 0.0, 0.0
                print("[greedy: temperature=0, no repetition penalty]")
            elif cmd == "/temp" and len(parts) > 1:
                args.temperature = float(parts[1]); print(f"[temperature={args.temperature}]")
            elif cmd == "/topp" and len(parts) > 1:
                args.top_p = float(parts[1]); print(f"[top_p={args.top_p}]")
            elif cmd == "/rep" and len(parts) > 2:
                args.rep_presence, args.rep_frequency = float(parts[1]), float(parts[2])
                print(f"[rep presence={args.rep_presence} freq={args.rep_frequency}]")
            else:
                print("[unknown command]")
            continue

        if not args.chat:
            state, logits, primed = new_session()      # fresh context each prompt
        ctx = build_ctx(user, primed)
        logits, state, p_n, p_dt = feed(model, state, tok.encode(ctx), logits, args.device)
        sys.stdout.write("Assistant:")
        sys.stdout.flush()
        _, logits, state, g_n, g_dt = generate(model, tok, state, logits, args)
        print(f"\n[prefill {p_n} tok @ {tps(p_n, p_dt)} | gen {g_n} tok in {g_dt:.1f}s @ {tps(g_n, g_dt)}]")
        primed = True


if __name__ == "__main__":
    main()
