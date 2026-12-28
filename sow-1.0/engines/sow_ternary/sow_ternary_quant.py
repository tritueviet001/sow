"""BitNet b1.58 ternary quantization-aware layer for the sow backbone.

The core of sow-ternary: a `BitLinear` (drop-in `nn.Linear`) whose weights are
ternary {-1, 0, +1} with mean-|W| scaling, trained with a straight-through
estimator (STE) so gradients flow around the non-differentiable rounding. Master
weights stay fp32 for the optimizer; every forward fake-quantizes to ternary and
activations to int8. Ported from microsoft/BitNet's b1.58 formula (MIT).

Kept as a standalone importable module for local inference + unit tests. The
Kaggle trainer (sow_ternary_train.py) inlines the SAME code verbatim, because
script kernels upload a single file and cannot import a sibling module — if you
edit one, edit both (test_sow_ternary_quant.py guards the math).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def weight_quant(w: torch.Tensor) -> torch.Tensor:
    """Fake-quantize weights to ternary * per-tensor scale (b1.58).

    scale s = 1/mean(|W|); ternary = clamp(round(W*s), -1, 1); returns ternary/s.
    Computed in fp32 on a detached copy, then cast back to the input dtype.
    """
    dt = w.dtype
    wf = w.detach().float()
    s = 1.0 / wf.abs().mean().clamp_(min=1e-5)
    return ((wf * s).round().clamp_(-1, 1) / s).to(dt)


def activation_quant(x: torch.Tensor) -> torch.Tensor:
    """Fake-quantize activations to int8 with per-token (last-dim) absmax scaling."""
    dt = x.dtype
    xf = x.detach().float()
    s = 127.0 / xf.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    return ((xf * s).round().clamp_(-128, 127) / s).to(dt)


class BitLinear(nn.Linear):
    """nn.Linear with b1.58 ternary weights + int8 activations, STE in the forward.

    The `x + (quant(x) - x).detach()` trick makes the forward use the quantized
    value while the backward sees an identity (gradient flows straight through the
    rounding). This exact autograd graph is why training must run WITHOUT
    torch.compile / TorchScript — either can rewrite the graph and silently kill
    the STE (see README gotchas).
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        x_q = x + (activation_quant(x) - x).detach()
        w_q = w + (weight_quant(w) - w).detach()
        return F.linear(x_q, w_q, self.bias).contiguous()


def get_ternary_codes(w: torch.Tensor) -> torch.Tensor:
    """Return the raw ternary codes {-1,0,+1} (int8) for a weight tensor.

    Used for inspection/packing and by the trainer's sanity print (verifies the
    quantizer is actually ternarizing — gotcha #3: a silenced STE trains as if
    full precision and this would show near-100% nonzero codes with no clustering).
    """
    s = 1.0 / w.detach().abs().mean().clamp_(min=1e-5)
    return (w.detach().float() * s).round().clamp_(-1, 1).to(torch.int8)


def ternary_stats(w: torch.Tensor) -> dict:
    """Fraction of weights mapping to each ternary code — a health check."""
    codes = get_ternary_codes(w)
    n = codes.numel()
    return {
        "neg": (codes == -1).sum().item() / n,
        "zero": (codes == 0).sum().item() / n,
        "pos": (codes == 1).sum().item() / n,
    }
