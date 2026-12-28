#!/usr/bin/env python3
"""RNN-mode inference for the BitNet-ternary sow-ternary model from sow_ternary_train.py.

Runs token-by-token (no CUDA kernel) on any GPU/CPU, and applies the same b1.58
fake-quant the model was trained with:
  * the 6 backbone projections per block (att r/k/v/o, ffn k/v) are ternarized ONCE
    at load: W -> round(clamp(W/mean(|W|)))*mean(|W|)  (values in {-s,0,+s})
  * their inputs are int8-quantized per forward (activation_quant), matching QAT
emb, head, LayerNorm/GroupNorm and the small LoRA matrices stay full precision.

The quantization is NOT optional. `sow-ternary-final.pth` stores the fp32 master
weights the optimizer needed, but every training forward saw the ternary values —
run the master weights raw and the model emits noise, not text. The trained model
IS the ternary one.

This is the Space's trimmed copy: it computes in fp32 and does one thing. The full
engine in the repo's engines/sow_ternary/ also carries the --fp32-eval /
--no-bitnet probes, the packed 2-bit checkpoint reader and a CLI — none of which
app.py reaches.

The state recurrence mirrors the sow_recurrence CUDA kernel exactly:
    decay = exp(-exp(w))          with  w = -softplus(-(w0 + tanh(xw@w1)@w2)) - 0.5
    sa    = state @ a             (a = -kk)
    state = state*decay + sa[:,None]*b[:,None,:] + v[:,None]*k[:,None,:]   (b = kk*a)
    y     = state @ r
Training template: "User: {prompt}\n\nAssistant: {body}\n\n" + token 0 (end-of-doc).
"""
import os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TOK_DIR = os.path.join(HERE, "tokenizer")
VOCAB = os.path.join(TOK_DIR, "sow_vocab.txt")

# backbone linear weights that were ternary during QAT (emb/head/LoRA are not)
BACKBONE_SUFFIXES = (
    "att.receptance.weight", "att.key.weight", "att.value.weight",
    "att.output.weight", "ffn.key.weight", "ffn.value.weight",
)


def is_backbone_linear(key):
    return key.startswith("blocks.") and key.endswith(BACKBONE_SUFFIXES)


def weight_quant(w):
    """Fake-quantize weights to ternary * per-tensor scale (b1.58).

    scale s = 1/mean(|W|); ternary = clamp(round(W*s), -1, 1); returns ternary/s.
    """
    s = 1.0 / w.detach().abs().mean().clamp_(min=1e-5)
    return (w.detach() * s).round().clamp_(-1, 1) / s


def activation_quant(x):
    """Fake-quantize activations to int8 with per-token (last-dim) absmax scaling."""
    s = 127.0 / x.detach().abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    return (x.detach() * s).round().clamp_(-128, 127) / s


def get_tokenizer():
    sys.path.insert(0, TOK_DIR)
    from sow_tokenizer import TRIE_TOKENIZER
    return TRIE_TOKENIZER(VOCAB)


def load_state_dict(path):
    """Read a training checkpoint. Trainer saves wrap the weights in a "model" key."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in sd and "emb.weight" not in sd:
        sd = sd["model"]
    return sd


def layer_norm(x, w, b, eps=1e-5):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def group_norm(x, w, b, H, eps=64e-5):
    C = x.shape[-1]
    xg = x.view(H, C // H)
    xg = (xg - xg.mean(dim=-1, keepdim=True)) / torch.sqrt(xg.var(dim=-1, keepdim=True, unbiased=False) + eps)
    return xg.reshape(C) * w + b


class SowTernaryRNN:
    """The sow-ternary architecture in deployed (ternary) form, computed in fp32.

    Arithmetic stays float32 throughout — the decay exp(-exp(w)) is
    precision-sensitive, and at 191M params a half-precision copy would save
    memory this Space does not need to save.
    """

    def __init__(self, sd, device):
        # auto-detect architecture from the state dict (supports any model size)
        self.n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
        self.vocab_size, self.n_embd = sd["emb.weight"].shape
        self.n_head, self.head_size = sd["blocks.0.att.r_k"].shape
        self.device, self.dtype = device, torch.float32
        self.z, n_ternary = {}, 0
        for k, v in sd.items():
            t = v.to(device=device, dtype=torch.float32)
            if is_backbone_linear(k):
                t = weight_quant(t)   # deploy-time ternary weights (still stored dense)
                n_ternary += 1
            self.z[k] = t
        self.n_ternary = n_ternary

    def _q(self, x):
        """int8-quantize an activation on its way into a ternary projection."""
        return activation_quant(x)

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
        decay = torch.exp(-torch.exp(w)).view(H, 1, N)
        rr = r.view(H, N, 1)
        kv = v.view(H, N, 1) @ k.view(H, 1, N)
        ab = (-kk).view(H, N, 1) @ (kk * a).view(H, 1, N)
        S = state * decay + state @ ab + kv
        y = (S @ rr).view(-1)

        y = group_norm(y, z[p + "ln_x.weight"], z[p + "ln_x.bias"], H)
        rk = (r.view(H, N) * k.view(H, N) * z[p + "r_k"]).sum(dim=-1, keepdim=True)
        y = y + (rk * v.view(H, N)).view(-1)
        return z[p + "output.weight"] @ self._q(y * g), S, x, v_first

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
        return z["head.weight"] @ x, state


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
