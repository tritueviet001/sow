#!/usr/bin/env python3
"""RNN-mode inference for the dense fp32 sow-math model from sow_math_train.py.

Runs token-by-token (no CUDA kernel) on any GPU/CPU. This trainer is DENSE, so by
default the weights are used as-is. Pass --bitnet for the post-hoc ternary probe,
which applies the same b1.58 fake-quant that sow-ternary uses during QAT:
  * the 6 backbone projection weights (att r/k/v/o, ffn k/v) are ternarized ONCE at
    load: W -> round(clamp(W/mean(|W|)))*mean(|W|)  (values in {-s,0,+s})
  * their inputs are int8-quantized per forward (activation_quant), matching QAT
emb, head, LayerNorm/GroupNorm and the small LoRA matrices stay full precision.

With --bitnet on, --fp32-eval skips the fake-quant again and runs the raw weights,
so the pair measures the quantization gap of this dense checkpoint.

The state recurrence mirrors the sow_recurrence CUDA kernel exactly:
    decay = exp(-exp(w))          with  w = -softplus(-(w0 + tanh(xw@w1)@w2)) - 0.5
    sa    = state @ a             (a = -kk)
    state = state*decay + sa[:,None]*b[:,None,:] + v[:,None]*k[:,None,:]   (b = kk*a)
    y     = state @ r
Training template: "User: {prompt}\n\nAssistant: {body}\n\n" + token 0 (end-of-doc).
"""
import os, sys, argparse, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sow_math_quant import weight_quant, activation_quant, ternary_stats  # shared with the trainer
from sow_math_vocab import resolve_vocab_map

TOK_DIR = os.path.join(HERE, "tokenizer")
VOCAB = os.path.join(TOK_DIR, "sow_vocab.txt")

# backbone linear weights that were ternary during QAT (emb/head/LoRA are not)
BACKBONE_SUFFIXES = (
    "att.receptance.weight", "att.key.weight", "att.value.weight",
    "att.output.weight", "ffn.key.weight", "ffn.value.weight",
)


def is_backbone_linear(key):
    return key.startswith("blocks.") and key.endswith(BACKBONE_SUFFIXES)


def get_tokenizer():
    sys.path.insert(0, TOK_DIR)
    from sow_tokenizer import TRIE_TOKENIZER
    return TRIE_TOKENIZER(VOCAB)


def layer_norm(x, w, b, eps=1e-5):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def group_norm(x, w, b, H, eps=64e-5):
    C = x.shape[-1]
    xg = x.view(H, C // H)
    xg = (xg - xg.mean(dim=-1, keepdim=True)) / torch.sqrt(xg.var(dim=-1, keepdim=True, unbiased=False) + eps)
    return xg.reshape(C) * w + b


class SowMathRNN:
    def __init__(self, sd, device, bitnet=False, fp32_eval=False, dtype=None, verbose=True,
                 already_ternary=False, vocab_map=None):
        # auto-detect architecture from the state dict (supports any model size)
        self.n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
        self.vocab_size, self.n_embd = sd["emb.weight"].shape
        self.n_head, self.head_size = sd["blocks.0.att.r_k"].shape
        if dtype is None:
            nparams = sum(v.numel() for v in sd.values())
            dtype = torch.half if (device == "cuda" and nparams > 1e9) else torch.float32
        self.device, self.dtype = device, dtype
        self.bitnet = bitnet
        self.quant_act = bitnet and not fp32_eval
        # A compact-trained checkpoint has a shrunken emb, so the encode/decode boundary is where the
        # real<->compact id translation has to happen (_fwd in, decode_id out). Prefix maps and maps
        # with nothing to do leave both as None and every id passes through untouched.
        self._fwd = self._inv = None
        if vocab_map and vocab_map.get("mode") == "compact":
            if int(vocab_map["vocab_size"]) != int(self.vocab_size):
                raise SystemExit(f"[vocab] vocab_map.npz says vocab_size {vocab_map['vocab_size']} but "
                                 f"this checkpoint's emb has {self.vocab_size} rows -- wrong map")
            self._fwd = torch.as_tensor(vocab_map["fwd"], dtype=torch.long, device=device)
            self._inv = torch.as_tensor(vocab_map["inv"], dtype=torch.long, device=device)
            if verbose:
                print(f"[vocab] compact map: {self.vocab_size} ids (from the {len(self._fwd)}-id vocab)")

        n_ternary = 0
        self.z = {}
        for k, v in sd.items():
            # keep att.w0 fp32 (decay = exp(-exp(w)) is precision-sensitive), like the reference
            d = torch.float32 if (dtype != torch.float32 and k.endswith("att.w0")) else dtype
            t = v.to(device=device, dtype=d)
            if bitnet and not fp32_eval and is_backbone_linear(k):
                if not already_ternary:
                    t = weight_quant(t)   # deploy-time ternary weights (fake-quant, still stored dense)
                n_ternary += 1
            self.z[k] = t
        if verbose:
            if not bitnet:
                print("[quant] dense fp32 weights, no quantization (pass --bitnet for the post-hoc ternary probe)")
            elif fp32_eval:
                print("[quant] --fp32-eval: master weights, no fake-quant (quantization gap probe)")
            else:
                st = ternary_stats(sd["blocks.0.att.key.weight"].float())
                print(f"[quant] ternarized {n_ternary} backbone matrices + int8 activations | "
                      f"blocks.0.att.key: -1={st['neg']:.1%} 0={st['zero']:.1%} +1={st['pos']:.1%}")

    def _q(self, x):
        """int8-quantize an activation vector when in ternary mode (else identity)."""
        return activation_quant(x) if self.quant_act else x

    def new_state(self):
        s = []
        for _ in range(self.n_layer):
            s.append([
                torch.zeros(self.n_embd, device=self.device, dtype=self.dtype),
                torch.zeros(self.n_head, self.head_size, self.head_size, device=self.device, dtype=torch.float32),
                torch.zeros(self.n_embd, device=self.device, dtype=self.dtype),
            ])
        return s

    def time_mixing(self, i, x, state, x_prev, v_first):
        z, H, N = self.z, self.n_head, self.head_size
        p = f"blocks.{i}.att."
        xx = x_prev - x
        xr = x + xx * z[p + "x_r"].view(-1)
        xw = x + xx * z[p + "x_w"].view(-1)
        xk = x + xx * z[p + "x_k"].view(-1)
        xv = x + xx * z[p + "x_v"].view(-1)
        xa = x + xx * z[p + "x_a"].view(-1)
        xg = x + xx * z[p + "x_g"].view(-1)

        # backbone projections: quantize the activation input to match QAT (LoRA stays fp)
        r = z[p + "receptance.weight"] @ self._q(xr)
        w = -F.softplus(-(z[p + "w0"].view(-1) + torch.tanh(xw @ z[p + "w1"]) @ z[p + "w2"])) - 0.5
        k = z[p + "key.weight"] @ self._q(xk)
        v = z[p + "value.weight"] @ self._q(xv)
        if i == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(z[p + "v0"].view(-1) + (xv @ z[p + "v1"]) @ z[p + "v2"])
        a = torch.sigmoid(z[p + "a0"].view(-1) + (xa @ z[p + "a1"]) @ z[p + "a2"])
        g = torch.sigmoid(xg @ z[p + "g1"]) @ z[p + "g2"]

        kk = k * z[p + "k_k"].view(-1)
        kk = F.normalize(kk.view(H, N), dim=-1, p=2.0).view(-1)
        k = k * (1 + (a - 1) * z[p + "k_a"].view(-1))

        # state recurrence (matches the sow_recurrence CUDA kernel)
        decay = torch.exp(-torch.exp(w)).view(H, 1, N).float()
        rr = r.view(H, N, 1).float()
        kv = v.view(H, N, 1).float() @ k.view(H, 1, N).float()
        ab = (-kk).view(H, N, 1).float() @ (kk * a).view(H, 1, N).float()
        S = state * decay + state @ ab + kv
        y = (S @ rr).view(-1).to(self.dtype)

        y = group_norm(y, z[p + "ln_x.weight"], z[p + "ln_x.bias"], H)
        rk = (r.view(H, N) * k.view(H, N) * z[p + "r_k"]).sum(dim=-1, keepdim=True)
        y = y + (rk * v.view(H, N)).view(-1)
        out = z[p + "output.weight"] @ self._q(y * g)
        return out, S, x, v_first

    def channel_mixing(self, i, x, x_prev):
        z = self.z
        p = f"blocks.{i}.ffn."
        xx = x_prev - x
        k = x + xx * z[p + "x_k"].view(-1)
        k = torch.relu(z[p + "key.weight"] @ self._q(k)) ** 2
        return z[p + "value.weight"] @ self._q(k), x

    @torch.no_grad()
    def forward(self, token, state):
        z = self.z
        if self._fwd is not None:          # a real token id -> the compact row emb actually has
            token = int(self._fwd[token])
        x = z["emb.weight"][token]
        x = layer_norm(x, z["blocks.0.ln0.weight"], z["blocks.0.ln0.bias"])
        v_first = None
        for i in range(self.n_layer):
            xn = layer_norm(x, z[f"blocks.{i}.ln1.weight"], z[f"blocks.{i}.ln1.bias"])
            dx, state[i][1], state[i][0], v_first = self.time_mixing(i, xn, state[i][1], state[i][0], v_first)
            x = x + dx
            xn = layer_norm(x, z[f"blocks.{i}.ln2.weight"], z[f"blocks.{i}.ln2.bias"])
            dx, state[i][2] = self.channel_mixing(i, xn, state[i][2])
            x = x + dx
        x = layer_norm(x, z["ln_out.weight"], z["ln_out.bias"])
        logits = z["head.weight"] @ x
        return logits, state

    def decode_id(self, index):
        """A generated index -> the REAL token id, for tok.decode and the token-0 stop test.
        Identity unless a compact map is loaded (then index is a row of the shrunken emb)."""
        return int(self._inv[index]) if self._inv is not None else int(index)


def sample(logits, temperature=1.0, top_p=0.9):
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = F.softmax(logits.float() / temperature, dim=-1)
    sp, si = torch.sort(probs, descending=True)
    csum = torch.cumsum(sp, dim=-1)
    cutoff = (csum >= top_p).nonzero()
    if len(cutoff) > 0:
        last = int(cutoff[0]) + 1
        sp, si = sp[:last], si[:last]
    sp = sp / sp.sum()
    idx = torch.multinomial(sp, 1)
    return int(si[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "kernel_out_math", "sow-math-final.pth"))
    ap.add_argument("--prompt", default=None, help="raw user prompt (wrapped in the training template)")
    ap.add_argument("--prompt-file", default=None, help="file with one prompt per line")
    ap.add_argument("--raw", default=None, help="feed text verbatim, no template")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--bitnet", action="store_true", help="post-hoc ternary probe: fake-quantize the backbone at load (this trainer is DENSE, so OFF by default)")
    ap.add_argument("--fp32-eval", action="store_true", help="run master weights without fake-quant (quantization-gap probe)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--vocab-map", default="",
                    help="vocab_map.npz for a compact-trained checkpoint (default: the copy next to "
                         "the weights, else data_pkg/)")
    ap.add_argument("--out", default=None, help="append prompt+completion to this file (json)")
    args = ap.parse_args()

    if args.raw is not None:
        prompts = [(args.raw, args.raw)]
    elif args.prompt_file is not None:
        with open(args.prompt_file) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        prompts = [(p, f"User: {p}\n\nAssistant:") for p in lines]
    elif args.prompt is not None:
        prompts = [(args.prompt, f"User: {args.prompt}\n\nAssistant:")]
    else:
        demo = ["What is the capital of France?", "Write a short poem about the sea.", "Solve: 17 * 23 = ?"]
        prompts = [(p, f"User: {p}\n\nAssistant:") for p in demo]

    print(f"[load] {args.weights} on {args.device}")
    from sow_math_packed_io import load_any
    sd, already_ternary = load_any(args.weights)
    vmap = resolve_vocab_map(args.weights, args.vocab_map,
                             want_vocab=int(sd["emb.weight"].shape[0]))
    model = SowMathRNN(sd, args.device, bitnet=args.bitnet, fp32_eval=args.fp32_eval,
                             already_ternary=already_ternary, vocab_map=vmap)
    tok = get_tokenizer()

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    results = []
    for user, ctx in prompts:
        state = model.new_state()
        ids = tok.encode(ctx)
        logits = None
        sync(); t0 = time.time()
        for t in ids:
            logits, state = model.forward(t, state)
        sync(); prefill_dt = time.time() - t0
        out_ids = []
        sync(); t0 = time.time()
        for _ in range(args.max_tokens):
            nxt = model.decode_id(sample(logits, args.temperature, args.top_p))
            if nxt == 0:
                break
            out_ids.append(nxt)
            logits, state = model.forward(nxt, state)
        sync(); gen_dt = time.time() - t0
        completion = tok.decode(out_ids)
        p_tps = len(ids) / prefill_dt if prefill_dt > 0 else 0
        g_tps = len(out_ids) / gen_dt if gen_dt > 0 else 0
        print("=" * 80)
        print(f"PROMPT: {user}")
        print(f"COMPLETION: {completion}")
        print(f"[prefill {len(ids)} tok @ {p_tps:.1f} tok/s | gen {len(out_ids)} tok in {gen_dt:.1f}s @ {g_tps:.1f} tok/s]")
        results.append({"prompt": user, "context": ctx, "completion": completion,
                        "gen_tokens": len(out_ids), "gen_tok_per_s": round(g_tps, 2)})

    if args.out:
        import json
        with open(args.out, "w") as f:
            json.dump({"weights": os.path.basename(args.weights), "bitnet": args.bitnet,
                       "fp32_eval": args.fp32_eval, "temperature": args.temperature,
                       "top_p": args.top_p, "max_tokens": args.max_tokens, "results": results},
                      f, ensure_ascii=False, indent=2)
        print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
