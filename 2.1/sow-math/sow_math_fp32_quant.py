########################################################################################################
# sow-math -- BitNet b1.58 ternary quantisation.  ⚠️ BẢN NÀY LÀ BẢN fp16 ĐÃ NGHỈ.
#
# Its names say it: `BitLinearFP16`, the `f16=` kwarg, and line ~139 does `x.half()`. It was renamed
# from `sow_math_fp16_quant.py` in RUNS.md 13 but never ported -- and nothing imports it, so it rots
# quietly. The LIVE implementation is the inline copy in `sow_math_train_fp32.py` (search for
# "inline copy of sow_math_fp32_quant.py"), which narrows to whatever `resolve_dtype()` returned
# (bf16 on sm_80+, fp32 otherwise) instead of hardcoding `.half()`.
#
# Ternary definition below is still the reference one (identical to sow-ternary / v3):
#   weight     s = mean(|W|) -> code = round(W / s).clamp(-1, 1). W_eff = code * s
#   activation per-token absmax int8: s = 127 / max|X| -> round(X*s).clamp(-128,127) / s
#   STE        x + (quant(x) - x).detach()  -- forward quantised, backward identity
#
# What narrowing is for: the GEMM operands ride the tensor cores, and the codes are exactly
# {-1, 0, +1} so narrowing them costs nothing. Everything that DECIDES a quantisation boundary stays
# fp32 -- `round(w / scale)` runs in fp32 even though `scale` is handed to the GEMM narrowed.
# The fp32 master weight and the optimiser stay fp32 (see README "vì sao không fp16 master").
########################################################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F

TERNARY_EPS = 1e-5

_CODE_CACHE = {}


def clear_code_cache():
    """Called once per training step. Codes are identical for the whole of a step (they only change
    when the optimiser writes the master), and a grad-checkpointed recompute re-derives them, so
    without a cache every ternary matrix is quantised twice per step. w._version increments on
    every in-place update, so a stale key can never survive an optimiser step even if this were
    never called."""
    _CODE_CACHE.clear()


def weight_quant(w):
    """b1.58 ternary weights, fp32. s = mean(|W|); the reference formula (sow_ternary_quant.py)."""
    dt = w.dtype
    wf = w.detach().float()
    s = wf.abs().mean().clamp_(min=TERNARY_EPS)
    return (wf / s).round_().clamp_(-1, 1).mul_(s).to(dt)


def activation_quant(x):
    """int8 activation fake-quant, per-token (last-dim) absmax. Keeps x's dtype."""
    dt = x.dtype
    xf = x.detach().float()
    s = 127.0 / xf.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    return (xf * s).round_().clamp_(-128, 127).div_(s).to(dt)


def ternary_codes(w, f16=True):
    """(code, scale) with W_eff = code * scale ~= w.

    Two things matter and both are deliberate:
      1. The rounding decision is made in fp32 (`wf / scale`), only the RESULT is narrowed.
      2. `scale` is `mean(|w|)` -- the dequantisation step, NOT its reciprocal. Getting that
         direction backwards makes every code round to 0 and turns the model into a pure residual
         network that still shows a falling loss (v3's bug #1, and sow-math-c's #2). The
         `[ternary]` report in the trainer exists to catch exactly that.
    """
    wf = w.detach().float()
    scale = wf.abs().mean().clamp_min(TERNARY_EPS)
    code = (wf / scale).round_().clamp_(-1.0, 1.0)
    if f16:
        return code.half(), scale.half()
    return code, scale


def cached_codes(w, f16=True):
    key = (w.data_ptr(), w._version, f16)
    hit = _CODE_CACHE.get(key)
    if hit is None:
        hit = ternary_codes(w, f16)
        if len(_CODE_CACHE) > 512:      # never grow without bound
            _CODE_CACHE.clear()
        _CODE_CACHE[key] = hit
    return hit


def ternary_stats(w):
    """-1 / 0 / +1 fractions. A healthy b1.58 layer sits near 33/33/33; ~0% zeros = dead
    quantiser (the STE was silenced, or the scale was inverted)."""
    code, _ = ternary_codes(w, f16=False)
    n = code.numel()
    return {"neg": (code == -1).sum().item() / n,
            "zero": (code == 0).sum().item() / n,
            "pos": (code == 1).sum().item() / n}


class TernaryLinearFn(torch.autograd.Function):
    """y = ste_quant(x) @ ternary(w)^T, with both GEMMs on tensor cores when f16.

        forward   xq = x + (actq(x) - x).detach();  W_eff = code * scale
                  y  = xq @ W_eff^T
        backward  dx = dy @ W_eff            (then STE hands it straight to x)
                  dw = dy^T @ xq             (dW_eff/dw == 1 under the STE, so no scale factor)

    `code` is NOT saved: it is rebuilt in backward. That is the v3 choice -- saving it would keep a
    second fp16 copy of the whole backbone alive from forward to backward, and rebuilding is a
    single pass over each matrix. With cache_codes the rebuild is free within a step anyway.
    """

    @staticmethod
    def forward(ctx, x, w, f16, cache):
        if f16:
            x = x.half()
        xq = x + (activation_quant(x) - x).detach()
        code, scale = (cached_codes if cache else ternary_codes)(w, f16)
        w_eff = code * scale
        ctx.save_for_backward(xq, w)
        ctx.f16 = bool(f16)
        ctx.cache = bool(cache)
        return xq @ w_eff.t()

    @staticmethod
    def backward(ctx, dy):
        xq, w = ctx.saved_tensors
        code, scale = (cached_codes if ctx.cache else ternary_codes)(w, ctx.f16)
        w_eff = code * scale
        dx = dy @ w_eff
        flat = dy.reshape(-1, dy.shape[-1])
        dw = flat.transpose(0, 1) @ xq.reshape(-1, xq.shape[-1])
        return dx, dw.to(w.dtype), None, None


def backbone_linear(x, w, bitnet=True, f16=True, cache=True):
    """The one entry point every backbone matmul goes through.

    bitnet=False  plain linear (fp16 operands when f16) -- the dense A/B arm.
    bitnet=True   TernaryLinearFn above.
    """
    if not bitnet:
        return F.linear(x.half(), w.half()) if f16 else F.linear(x, w)
    return TernaryLinearFn.apply(x, w, f16, cache)


class BitLinearFP16(nn.Linear):
    """nn.Linear subclass so every line of the reference init code keeps working untouched."""

    def __init__(self, in_features, out_features, bitnet=True, f16=True, cache=True, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.bitnet = bitnet
        self.f16 = f16
        self.cache_codes = cache

    def forward(self, x):
        return backbone_linear(x, self.weight, self.bitnet, self.f16, self.cache_codes)


def make_backbone_linear(args, in_features, out_features):
    return BitLinearFP16(in_features, out_features, bitnet=args.bitnet, f16=args.fp16,
                         cache=args.cache_codes)
