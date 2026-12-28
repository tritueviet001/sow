#!/usr/bin/env python3
"""RNN-mode inference for the ternary + DeepEmbed model from sow_deepembed_train.py.

Runs token-by-token (no CUDA kernel) on any GPU/CPU, and reflects the *deployed* model
rather than the fp32 master weights:
  * the 6 backbone projections (att r/k/v/o, ffn k/v) are ternarized ONCE at load —
    W -> round(clamp(W/mean(|W|)))*mean(|W|), values in {-s,0,+s};
  * their inputs are int8-quantized per forward (activation_quant), matching QAT.
emb, head, LayerNorm/GroupNorm, the LoRA matrices and DeepEmbed (s_emb/s_emb_x/s0/s1/s2)
stay full precision, exactly as during training.

DeepEmbed in RNN mode is one row read per token:

    semb = s_emb[idx] (+ s_emb_x @ x_emb  if not folded)      # d*d numbers
    ss   = (x @ s1) @ semb.view(d, d)                         # d numbers
    ffn  = value( relu(key(x_shifted))^2 * ((ss @ s2) + s0) )

--fold does what rwkv_v7a_demo.py does at load time: s_emb += ln0(emb) @ s_emb_x.T, after
which s_emb_x is dead weight. It is exact (x_emb is a pure function of idx), costs ~150
GFLOP + 0.8GB once, and buys back one [d*d, C] matvec per layer per token. Off by default
because that matvec is 0.2 MFLOP — the fold only pays off on a real serving path (and
sow_deepembed_export.py folds anyway, so packed checkpoints arrive pre-folded).

A checkpoint without s_emb (deep_emb_dim=0, i.e. a plain sow-ternary run) loads fine.

Training template: "User: {prompt}\n\nAssistant: {body}\n\n" + token 0 (end-of-doc).
"""
import os, sys, argparse, time, math
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# single source of truth: the quantizer lives in the trainer (its ensure_compatible_torch()
# is __main__-guarded, so importing it here cannot trigger a torch reinstall)
from sow_deepembed_train import weight_quant, activation_quant, ternary_stats

TOK_DIR = os.path.join(HERE, "tokenizer")
VOCAB = os.path.join(TOK_DIR, "sow_vocab.txt")

# backbone linear weights that were ternary during QAT (emb/head/LoRA/DeepEmbed are not)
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


def fold_s_emb_x(sd, n_layer, verbose=True):
    """s_emb += ln0(emb) @ s_emb_x.T, then drop s_emb_x — the merge rwkv_v7a_demo.py does at
    load. Exact: the trainer feeds s_emb_x exactly ln0(emb[idx]), a pure function of idx.

    Mutates and returns sd. No-op if there is no s_emb_x left to fold."""
    if f"blocks.0.ffn.s_emb_x.weight" not in sd:
        return sd
    emb = F.layer_norm(sd["emb.weight"].float(), (sd["emb.weight"].shape[-1],),
                       sd["blocks.0.ln0.weight"].float(), sd["blocks.0.ln0.bias"].float())
    for i in range(n_layer):
        k, kx = f"blocks.{i}.ffn.s_emb.weight", f"blocks.{i}.ffn.s_emb_x.weight"
        sd[k] = (sd[k].float() + emb @ sd[kx].float().t()).to(sd[k].dtype)
        del sd[kx]
    if verbose:
        print(f"[fold] merged s_emb_x into s_emb for {n_layer} layers (s_emb_x dropped)")
    return sd


class SowDeepEmbedRNN:
    def __init__(self, sd, device, bitnet=True, fp32_eval=False, dtype=None, verbose=True,
                 already_ternary=False, fold=False, disk_embed=None):
        # auto-detect architecture from the state dict (supports any model size)
        self.n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
        self.vocab_size, self.n_embd = sd["emb.weight"].shape
        self.n_head, self.head_size = sd["blocks.0.att.r_k"].shape

        # DeepEmbed is optional: no s_emb -> plain sow-ternary checkpoint
        semb_key = "blocks.0.ffn.s_emb.weight"
        self.disk = disk_embed
        if disk_embed is not None:
            # the table lives in a file; sd must NOT also carry it (that is the whole point)
            assert semb_key not in sd, "disk_embed given but the checkpoint still holds s_emb"
            assert disk_embed.n_layer == self.n_layer and disk_embed.vocab == self.vocab_size, \
                f"disk table is {disk_embed.n_layer}x{disk_embed.vocab}, model is {self.n_layer}x{self.vocab_size}"
            self.deep_emb_dim = disk_embed.d
        elif semb_key in sd:
            dd = sd[semb_key].shape[1]
            self.deep_emb_dim = int(round(math.sqrt(dd)))
            assert self.deep_emb_dim ** 2 == dd, f"s_emb row {dd} is not a square d*d"
        else:
            self.deep_emb_dim = 0
        if fold and self.deep_emb_dim:
            sd = fold_s_emb_x(sd, self.n_layer, verbose=verbose)
        self.folded = self.deep_emb_dim > 0 and "blocks.0.ffn.s_emb_x.weight" not in sd

        if dtype is None:
            nparams = sum(v.numel() for v in sd.values())
            dtype = torch.half if (device == "cuda" and nparams > 1e9) else torch.float32
        self.device, self.dtype = device, dtype
        self.bitnet = bitnet
        self.quant_act = bitnet and not fp32_eval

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
                print("[quant] --no-bitnet: running raw weights (no ternarization)")
            elif fp32_eval:
                print("[quant] --fp32-eval: master weights, no fake-quant (quantization gap probe)")
            else:
                st = ternary_stats(sd["blocks.0.att.key.weight"].float())
                print(f"[quant] ternarized {n_ternary} backbone matrices + int8 activations | "
                      f"blocks.0.att.key: -1={st['neg']:.1%} 0={st['zero']:.1%} +1={st['pos']:.1%}")
            if self.deep_emb_dim and self.disk is not None:
                print(f"[deepembed] d={self.deep_emb_dim}, table ON DISK "
                      f"({self.disk.backend}, {self.disk.nbytes/1e6:.1f} MB, "
                      f"{self.disk.n_layer * self.disk.vocab * self.disk.dd:,} lookup params), folded")
            elif self.deep_emb_dim:
                n_demb = sum(v.numel() for k, v in self.z.items() if ".s_emb" in k)
                print(f"[deepembed] d={self.deep_emb_dim}, {n_demb:,} lookup params in RAM, "
                      f"{'folded (s_emb_x merged)' if self.folded else 's_emb_x kept separate'}")
            else:
                print("[deepembed] none in this checkpoint (plain sow-ternary)")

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

    def channel_mixing(self, i, x, x_prev, idx, x_emb):
        z = self.z
        p = f"blocks.{i}.ffn."
        xx = x_prev - x
        k = x + xx * z[p + "x_k"].view(-1)
        k = torch.relu(z[p + "key.weight"] @ self._q(k)) ** 2
        if self.deep_emb_dim:
            d = self.deep_emb_dim
            # ONE row per token per layer — from the file if the table is on disk, else RAM
            semb = self.disk.row(i, idx) if self.disk is not None else z[p + "s_emb.weight"][idx]
            if not self.folded:
                semb = semb + z[p + "s_emb_x.weight"] @ x_emb
            ss = (x @ z[p + "s1"]) @ semb.view(d, d)
            k = k * ((ss @ z[p + "s2"]) + z[p + "s0"])
        return z[p + "value.weight"] @ self._q(k), x

    @torch.no_grad()
    def forward(self, token, state):
        z = self.z
        x = z["emb.weight"][token]
        x = layer_norm(x, z["blocks.0.ln0.weight"], z["blocks.0.ln0.bias"])
        x_emb = x                      # what the trainer feeds s_emb_x — see forward_features
        v_first = None
        for i in range(self.n_layer):
            xn = layer_norm(x, z[f"blocks.{i}.ln1.weight"], z[f"blocks.{i}.ln1.bias"])
            dx, state[i][1], state[i][0], v_first = self.time_mixing(i, xn, state[i][1], state[i][0], v_first)
            x = x + dx
            xn = layer_norm(x, z[f"blocks.{i}.ln2.weight"], z[f"blocks.{i}.ln2.bias"])
            dx, state[i][2] = self.channel_mixing(i, xn, state[i][2], token, x_emb)
            x = x + dx
        x = layer_norm(x, z["ln_out.weight"], z["ln_out.bias"])
        logits = z["head.weight"] @ x
        return logits, state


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
    ap.add_argument("--weights", default=os.path.join(HERE, "kernel_out", "sow-deepembed-ternary-final.pth"))
    ap.add_argument("--prompt", default=None, help="raw user prompt (wrapped in the training template)")
    ap.add_argument("--prompt-file", default=None, help="file with one prompt per line")
    ap.add_argument("--raw", default=None, help="feed text verbatim, no template")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--no-bitnet", dest="bitnet", action="store_false", help="checkpoint is plain fp32 (no ternary)")
    ap.add_argument("--fp32-eval", action="store_true", help="run master weights without fake-quant (quantization-gap probe)")
    ap.add_argument("--fold", action="store_true", help="merge s_emb_x into s_emb at load (rwkv_v7a deployment form)")
    ap.add_argument("--disk-embed", default=None,
                    help="directory from sow_deepembed_diskembed.py: read s_emb rows from the file "
                         "instead of loading the table into RAM (overrides --weights)")
    ap.add_argument("--disk-backend", default="mmap", help="mmap | pread | ram")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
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
        demo = ["123 + 456 = ?", "-780 - 219 = ?", "999 + 999 = ?"]
        prompts = [(p, f"User: {p}\n\nAssistant:") for p in demo]

    disk = None
    if args.disk_embed:
        print(f"[load] {args.disk_embed} (s_emb on disk, {args.disk_backend}) on {args.device}")
        from sow_deepembed_diskembed import open_disk_model
        sd, already_ternary, disk = open_disk_model(args.disk_embed, backend=args.disk_backend,
                                                    device=args.device)
    else:
        print(f"[load] {args.weights} on {args.device}")
        from sow_deepembed_packed_io import load_any
        sd, already_ternary = load_any(args.weights)
    model = SowDeepEmbedRNN(sd, args.device, bitnet=args.bitnet, fp32_eval=args.fp32_eval,
                            already_ternary=already_ternary, fold=args.fold, disk_embed=disk)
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
            nxt = sample(logits, args.temperature, args.top_p)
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
                       "fp32_eval": args.fp32_eval, "folded": model.folded,
                       "deep_emb_dim": model.deep_emb_dim, "temperature": args.temperature,
                       "top_p": args.top_p, "max_tokens": args.max_tokens, "results": results},
                      f, ensure_ascii=False, indent=2)
        print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
