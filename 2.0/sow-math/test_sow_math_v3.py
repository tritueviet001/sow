"""Numeric checks on sow_math_train_v3.py's storage layer.

    python3 test_sow_math_v3.py

Why this file exists rather than "the smoke run passed": apply_init_weight zeroes
att.output and ffn.value, so EVERY block's output is exactly 0 at init and the
model trains as a pure residual network no matter what the other four matrices
contain. A completely dead ternary quantiser therefore produced a healthy-looking
falling loss (11.14 -> 4.23 over 60 steps, on grid with the fixed version to three
decimals). Loss is not evidence here. These checks compare the tensors.

Both bugs this file caught:
  1. b1.58 scale inverted -- effective_weight_fp32 multiplied by mean|W| instead of
     dividing, so every ternary code rounded to 0 (100% zeros, six dead matrices).
  2. _base_fp32() returned the master itself when store_int8=False, and
     effective_weight_fp32() rounds in place -- so the backward pass recomputed a
     DIFFERENT weight than the forward used. Surfaced as a dx mismatch the size of dx.
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v3", os.path.join(HERE, "sow_math_train_v3.py"))
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def ref_ternary(w):
    """Exactly sow-ternary/sow_ternary_quant.weight_quant()."""
    s = 1.0 / w.abs().mean().clamp(min=1e-5)
    return (w * s).round().clamp(-1, 1) / s


print(f"[env] device={dev}")
print("== 1. int8 master round-trip ==")
w = torch.randn(256, 512, device=dev) * 0.05
cfg = dict(v3.CFG)
cfg.update(store_int8=True, sr_writeback=True, bitnet=True, linear_dtype="fp32")
m = v3.Int8Master(w.clone(), "t", cfg)
rel = float((m._base_fp32() - w).norm() / w.norm())
check("dequant relative error < 1%", rel < 0.01, f"(rel={rel:.2e})")

print("== 2. ternary matches the reference formula ==")
cfg2 = dict(cfg)
cfg2["store_int8"] = False
m2 = v3.Int8Master(w.clone(), "t", cfg2)
err = float((m2.effective_weight_fp32() - ref_ternary(w)).abs().max())
check("effective_weight == reference weight_quant", err < 1e-6, f"(max|d|={err:.2e})")
nz = float((m2.effective_weight_fp32() != 0).float().mean())
check("ternary codes are not all zero", nz > 0.5, f"(nonzero={nz:.2f})")

print("== 3. forward/backward == plain autograd on the effective weight ==")
B, T, N, M = 2, 64, 512, 256
x0 = torch.randn(B, T, N, device=dev)
dy = torch.randn(B, T, M, device=dev)
w_eff = ref_ternary(w).detach()

xr = x0.clone().requires_grad_(True)
y_ref = xr @ w_eff.t()
y_ref.backward(dy)
dx_ref = xr.grad

x3 = x0.clone().requires_grad_(True)
m3 = v3.Int8Master(w.clone(), "t", cfg2)
# apply_grad=False: only dx is under test here, the update is checked in 4 and 5
y3 = v3._Int8TernaryLinear.apply(x3, m3, False)
y3.backward(dy)
check("forward matches", float((y3 - y_ref.detach()).abs().max()) < 1e-4,
      f"(max|d|={float((y3 - y_ref.detach()).abs().max()):.2e})")
check("dx matches (catches the aliasing bug)", float((x3.grad - dx_ref).abs().max()) < 1e-4,
      f"(max|d|={float((x3.grad - dx_ref).abs().max()):.2e})")

print("== 4. the int8 master actually moves ==")
m4 = v3.Int8Master(w.clone(), "t", cfg)
m4.lr = 2e-4
before, q_before = m4._base_fp32().clone(), m4.q.clone()
dw = dy.reshape(-1, M).t() @ x0.reshape(-1, N)
for _ in range(20):
    m4.apply_update(dw)
after = m4._base_fp32()
moved = float((after - before).norm() / before.norm())
check("weights moved after 20 steps", moved > 1e-4, f"(rel move={moved:.3e})")
check("int8 codes changed", int((m4.q != q_before).sum()) > 0,
      f"({int((m4.q != q_before).sum())} of {m4.q.numel()} codes changed)")
check("no NaN/Inf", bool(torch.isfinite(after).all()))

print("== 5. sub-LSB updates survive ONLY with stochastic rounding ==")
# An update far below one int8 step: deterministic rounding must lose it entirely,
# stochastic rounding must preserve it. This is the whole justification for sr_writeback
# and the reason an int8 master is trainable at all.
tiny = torch.full((256, 512), 1e-9, device=dev)
res = {}
for sr in (False, True):
    c = dict(cfg)
    c["sr_writeback"] = sr
    mm = v3.Int8Master(w.clone(), "t", c)
    mm.lr = 1e-3
    q0 = mm.q.clone()
    for _ in range(64):
        mm.apply_update(tiny)
    res[sr] = int((mm.q != q0).sum())
check("deterministic rounding loses the update", res[False] == 0, f"(changed={res[False]})")
check("stochastic rounding keeps it", res[True] > 0, f"(changed={res[True]})")

print("== 6. the fp16 tensor-core path agrees with the fp32 path ==")
# fp16 is the throughput default (T4: 65 TFLOPS vs 8.1 fp32). It must not move the
# numbers beyond fp16 rounding. Compared against fp32 ON THE SAME int8 MASTER --
# comparing against the raw-w reference above would just be measuring the storage
# quantiser, not the fp16 path.
c32, c16 = dict(cfg), dict(cfg)
c32["linear_dtype"], c16["linear_dtype"] = "fp32", "fp16"
m32 = v3.Int8Master(w.clone(), "t", c32)
m16 = v3.Int8Master(w.clone(), "t", c16)
x32 = x0.clone().requires_grad_(True)
y32 = v3._Int8TernaryLinear.apply(x32, m32, False)
y32.backward(dy)
x16 = x0.clone().requires_grad_(True)
y16 = v3._Int8TernaryLinear.apply(x16, m16, False)
y16.backward(dy)
rel_f = float((y16 - y32.detach()).norm() / y32.detach().norm())
rel_d = float((x16.grad - x32.grad).norm() / x32.grad.norm())
check("fp16 forward within 1% of fp32", rel_f < 0.01, f"(rel={rel_f:.2e})")
check("fp16 dx within 1% of fp32", rel_d < 0.01, f"(rel={rel_d:.2e})")
code16, inv16 = m16.codes(True)
check("fp16 codes are still exactly {-1,0,+1}", bool(((code16 == -1) | (code16 == 0)
                                                      | (code16 == 1)).all()))

print()
print("FAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
