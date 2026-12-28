"""Real 2-bit-packed ternary checkpoint format for the BitNet-quantized sow backbone.

`sow-ternary-final.pth` stores fp32 master weights for every matrix (needed during
training for the optimizer — see TRACKING.md "vi sao file size van lon"). This
module does the packing QAT never does at save time: the 6 backbone matrices
per block (already constrained to {-1,0,+1} * one fp32 scale by weight_quant)
collapse to 2 bits/weight, and everything never ternarized (emb/head/LoRA/
norms) drops to fp16 — no precision lost beyond what the deployed model
already uses.

sow_ternary_export.py writes this; sow_ternary_chat.py/sow_ternary_eval.py/sow_ternary_infer.py load it
transparently via `load_any()`.
"""
import torch

from sow_ternary_infer import is_backbone_linear
from sow_ternary_quant import get_ternary_codes

MAGIC = "sow-ternary-packed-v1"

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


def export_packed(sd: dict) -> dict:
    """Dense fp32 state dict -> {magic, packed: {key: {codes, shape, alpha}}, dense: {key: fp16}}."""
    packed, dense = {}, {}
    for k, w in sd.items():
        if is_backbone_linear(k):
            wf = w.float()
            codes = get_ternary_codes(wf)
            alpha = wf.abs().mean().item()
            packed[k] = {"codes": pack_codes(codes), "shape": tuple(w.shape), "alpha": alpha}
        else:
            dense[k] = w.half()
    return {"magic": MAGIC, "packed": packed, "dense": dense}


def is_packed_file(obj) -> bool:
    return isinstance(obj, dict) and obj.get("magic") == MAGIC


def load_packed(obj: dict) -> dict:
    """Packed dict -> dense state dict (backbone reconstructed to real ternary*alpha values)."""
    sd = {k: v.float() for k, v in obj["dense"].items()}
    for k, p in obj["packed"].items():
        sd[k] = unpack_codes(p["codes"], p["shape"]).float() * p["alpha"]
    return sd


def load_any(path: str):
    """Load either a plain checkpoint or a packed one.

    Returns (state_dict, already_ternary) — already_ternary tells the model
    constructor the 6 backbone matrices are exact ternary values already, so
    it should skip re-running weight_quant on them (which would rescale by
    the ternary pattern's own density instead of the trained magnitude).
    """
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if is_packed_file(obj):
        return load_packed(obj), True
    sd = obj
    if "model" in sd and "emb.weight" not in sd:
        sd = sd["model"]
    return sd, False
