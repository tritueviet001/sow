"""Checkpoint loading for sow-match, plus the 2-bit-packed ternary format.

`load_any()` is what sow_match_chat.py / sow_match_eval.py / sow_match_infer.py call: it accepts a
plain `sow-match-final.pth`, a training `ckpt_latest.pt` (unwraps the "model" key), or
a 2-bit-packed file, and reports which kind it got.

The packing half is inherited from sow-ternary, where QAT constrains the 6
backbone matrices per block to {-1,0,+1} * one fp32 scale so they collapse to
2 bits/weight losslessly. **This trainer is dense**, so a checkpoint from it has
no ternary structure — packing one is a post-hoc quantization experiment (same
thing --bitnet does at load time), not a lossless re-encoding. Copy
sow-ternary/sow_ternary_export.py here if you want to try it, and re-measure
exact-match before trusting the result.
"""
import torch

from sow_match_infer import is_backbone_linear
from sow_match_quant import get_ternary_codes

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
