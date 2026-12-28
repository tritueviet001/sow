"""Packed checkpoint format for the ternary + DeepEmbed model.

`sow-deepembed-ternary-final.pth` stores fp32 master weights for everything, because the
optimizer needs them during training — ternary is a forward-time constraint there, not a
storage format. This module does the packing that QAT never does at save time.

Two different quantizers, because the two halves of this model are different animals:

  backbone (att r/k/v/o, ffn k/v)  ->  2 bits/weight + ONE fp32 scale per matrix.
      Already constrained to {-1,0,+1} * mean(|W|) by weight_quant during training, so
      this is lossless with respect to the deployed model.

  DeepEmbed s_emb [vocab, d*d]     ->  fp16 | int8 | ternary, with a PER-ROW scale.
      Never quantized during training (it is an embedding — the BitNet-LLM recipe keeps
      those full precision), so anything below fp16 here is a real, new approximation and
      must be measured, not assumed. Per-row and not per-tensor: each row is an
      independent d x d matrix for one token, and their magnitudes differ by orders of
      magnitude (a digit token that appeared 8M times vs one that never appeared).

Everything else (emb, head, LoRA, norms, s0/s1/s2) drops to fp16.

sow_deepembed_export.py writes this; sow_deepembed_infer.py loads it via `load_any()`.
"""
import torch

from sow_deepembed_infer import is_backbone_linear
from sow_deepembed_train import get_ternary_codes

MAGIC = "sow-deepembed-ternary-packed-v1"
S_EMB_MODES = ("fp16", "int8", "ternary")

# 2-bit code -> ternary value, indexed by the raw 2-bit pattern (0b00/0b01/0b10)
_UNPACK_LUT = torch.tensor([0, 1, -1, 0], dtype=torch.int8)


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """int8 {-1,0,+1} tensor (any shape) -> flat uint8 tensor, 4 codes/byte."""
    flat = codes.flatten()
    bits = torch.zeros(flat.numel(), dtype=torch.uint8)
    bits[flat == 1] = 0b01
    bits[flat == -1] = 0b10
    pad = (-bits.numel()) % 4
    if pad:
        bits = torch.cat([bits, torch.zeros(pad, dtype=torch.uint8)])
    bits = bits.view(-1, 4)
    return (bits[:, 0] | (bits[:, 1] << 2) | (bits[:, 2] << 4) | (bits[:, 3] << 6)).contiguous()


def unpack_codes(packed: torch.Tensor, shape) -> torch.Tensor:
    numel = 1
    for s in shape:
        numel *= s
    b = torch.stack([packed & 0b11, (packed >> 2) & 0b11, (packed >> 4) & 0b11, (packed >> 6) & 0b11], dim=1)
    return _UNPACK_LUT[b.flatten()[:numel].long()].view(shape)


def quant_rows(w: torch.Tensor, mode: str) -> dict:
    """[V, dd] fp32 -> {mode, shape, scales, codes}. One scale per row (per token)."""
    assert mode in S_EMB_MODES, mode
    wf = w.float()
    if mode == "fp16":
        return {"mode": "fp16", "shape": tuple(w.shape), "codes": wf.half()}
    if mode == "int8":
        scales = wf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
        codes = (wf / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
        return {"mode": "int8", "shape": tuple(w.shape), "scales": scales, "codes": codes}
    scales = wf.abs().mean(dim=-1).clamp(min=1e-8)          # ternary: b1.58 alpha, per row
    codes = (wf / scales[:, None]).round().clamp(-1, 1).to(torch.int8)
    return {"mode": "ternary", "shape": tuple(w.shape), "scales": scales, "codes": pack_codes(codes)}


def dequant_rows(p: dict) -> torch.Tensor:
    if p["mode"] == "fp16":
        return p["codes"].float()
    if p["mode"] == "int8":
        return p["codes"].float() * p["scales"][:, None]
    return unpack_codes(p["codes"], p["shape"]).float() * p["scales"][:, None]


def rowq_bytes(shape, mode: str) -> int:
    """Bytes on disk for one s_emb table under each mode (scales included)."""
    v, dd = shape
    if mode == "fp16":
        return v * dd * 2
    if mode == "int8":
        return v * dd + v * 4
    return (v * dd + 3) // 4 + v * 4


def is_s_emb(key: str) -> bool:
    return key.startswith("blocks.") and key.endswith("ffn.s_emb.weight")


def export_packed(sd: dict, s_emb_mode: str = "fp16", fold: bool = True) -> dict:
    """Dense fp32 state dict -> packed object. `fold` merges s_emb_x into s_emb first
    (rwkv_v7a's deployment form), so the quantizer sees the values inference actually uses."""
    assert s_emb_mode in S_EMB_MODES, f"s_emb_mode must be one of {S_EMB_MODES}"
    sd = dict(sd)
    n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    folded = False
    if fold and "blocks.0.ffn.s_emb_x.weight" in sd:
        from sow_deepembed_infer import fold_s_emb_x
        sd = fold_s_emb_x(sd, n_layer)
        folded = True

    packed, rowq, dense = {}, {}, {}
    for k, w in sd.items():
        if is_backbone_linear(k):
            wf = w.float()
            packed[k] = {"codes": pack_codes(get_ternary_codes(wf)), "shape": tuple(w.shape),
                         "alpha": wf.abs().mean().item()}
        elif is_s_emb(k):
            rowq[k] = quant_rows(w, s_emb_mode)
        else:
            dense[k] = w.half()
    return {"magic": MAGIC, "packed": packed, "rowq": rowq, "dense": dense,
            "meta": {"s_emb_mode": s_emb_mode, "folded": folded, "n_layer": n_layer}}


def is_packed_file(obj) -> bool:
    return isinstance(obj, dict) and obj.get("magic") == MAGIC


def load_packed(obj: dict, lean: bool = False) -> dict:
    """Packed object -> dense state dict (backbone reconstructed to real ternary*alpha).

    `lean` CONSUMES obj: every source tensor is popped as it is converted, so the fp16/int8
    original is freed before the next fp32 one is allocated. Same result, ~235 MB lower peak
    RSS on this checkpoint — which only matters when the point of the run is peak RSS
    (sow_deepembed_memory.py). Off by default so obj stays reusable.
    """
    if not lean:
        sd = {k: v.float() for k, v in obj["dense"].items()}
        for k, p in obj["packed"].items():
            sd[k] = unpack_codes(p["codes"], p["shape"]).float() * p["alpha"]
        for k, p in obj.get("rowq", {}).items():
            sd[k] = dequant_rows(p)
        return sd
    sd = {}
    dense = obj["dense"]
    for k in list(dense):
        sd[k] = dense.pop(k).float()
    pk = obj["packed"]
    for k in list(pk):
        p = pk.pop(k)
        sd[k] = unpack_codes(p["codes"], p["shape"]).float() * p["alpha"]
    rq = obj.get("rowq") or {}
    for k in list(rq):
        sd[k] = dequant_rows(rq.pop(k))
    return sd


def load_any(path: str, lean: bool = False):
    """Load either a plain checkpoint or a packed one.

    Returns (state_dict, already_ternary) — already_ternary tells the model constructor the 6
    backbone matrices are exact ternary values already, so it should skip re-running
    weight_quant on them (which would rescale by the ternary pattern's own density instead of
    the trained magnitude). DeepEmbed is never re-quantized at load either way.
    """
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if is_packed_file(obj):
        return load_packed(obj, lean=lean), True
    sd = obj
    if "model" in sd and "emb.weight" not in sd:
        sd = sd["model"]
    return sd, False
