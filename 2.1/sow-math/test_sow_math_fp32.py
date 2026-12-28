#!/usr/bin/env python3
########################################################################################################
# Unit + equivalence tests for sow-math bf16.
#
# 2.0/sow-math/V3_TRACKING.md records two bugs that both trained happily with a falling loss (an
# inverted b1.58 scale, and a master that overwrote itself). The conclusion there -- "loss is a bad
# measuring stick" -- is why every claim below is checked against an independent computation:
#
#   0. the dtype policy: auto -> bf16 where the card has it, else fp32; fp16 is refused outright
#   1. the b1.58 quantiser reproduces the reference formula, and its scale points the right way
#   2. the narrowed GEMM layer == a plain autograd Linear on the STE effective weight (fwd + bwd)
#   3. the decay convention: the bf16 recurrence kernel on the RAW w == the fp32 kernel on w_sow
#      (and the wrong pairing is measurably different -- this is the bug that made every grad NaN)
#   4. bf16 recurrence kernel == fp32 recurrence kernel, identical inputs
#   5. a few fused kernels against their obvious eager form
#   6. THE BIG ONE: the fused arm and the eager arm, identical weights and identical batches, must
#      give the same loss AND the same per-parameter gradients -- that is what validates all eight
#      kernels collectively
#   7. the trainer's embedded kernel sources are not stale
#
#   python3 test_sow_math_fp32.py
########################################################################################################

import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sow_math_train_fp32 as T

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BF = torch.bfloat16
HAS_BF16 = T.bf16_native()
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")


def close(a, b, tol, name):
    d = float((a.float() - b.float()).abs().max())
    check(name, d <= tol, f"max|d|={d:.3e} tol={tol:.1e}")
    return d


def finite(t):
    return bool(torch.isfinite(t).all())


torch.manual_seed(0)

########################################################################################################
print("\n== 0. dtype policy (no auto; bf16 only where the tensor cores are REAL) ==")
c = dict(T.CFG)
d = T.resolve_dtype(c)
if HAS_BF16:
    check("bf16 default -> bf16 on a card with real bf16 tensor cores",
          d == "bf16" and c["dtype"] == "bf16" and c["bf16"] and c["compute_dt"] == BF)
else:
    check("bf16 default -> fp32 where the card has no bf16 tensor cores (never fp16)",
          d == "fp32" and c["compute_dt"] is None and c["bf16"] is False)

# Pretend to be a T4: torch ADVERTISES bf16 there (it counts EMULATION), the tensor cores are absent.
_real_bf16_native = T.bf16_native
T.bf16_native = lambda: False
try:
    c2 = dict(T.CFG, dtype="bf16", use_fused=True, head_bf16=True)
    d2 = T.resolve_dtype(c2)
    check("a T4-like card (bf16 only emulated) is FORCED to fp32, fused + head off",
          d2 == "fp32" and c2["compute_dt"] is None and c2["bf16"] is False
          and c2["use_fused"] is False and c2["head_bf16"] is False,
          f"dtype={c2['dtype']} fused={c2['use_fused']} head_bf16={c2['head_bf16']}")

    try:
        T.resolve_dtype(dict(T.CFG, dtype="auto"))
        check("dtype=auto is gone (it hid which path you got)", False)
    except SystemExit:
        check("dtype=auto is gone (it hid which path you got)", True)
finally:
    T.bf16_native = _real_bf16_native

c3 = dict(T.CFG, dtype="fp32", use_fused=True, head_bf16=True)
T.resolve_dtype(c3)
check("fp32 switches the bf16-only fused kernels AND the narrowed head off",
      c3["dtype"] == "fp32" and c3["use_fused"] is False and c3["head_bf16"] is False,
      f"fused={c3['use_fused']} head_bf16={c3['head_bf16']}")

try:
    T.resolve_dtype(dict(T.CFG, dtype="fp16"))
    check("fp16 is refused (retired, it overflowed this model)", False)
except SystemExit:
    check("fp16 is refused (retired, it overflowed this model)", True)

C, H, N = 128, 2, 64
B, Tn = 2, 64

########################################################################################################
print("\n== 1. b1.58 quantiser ==")
w = torch.randn(64, 128, device=DEV) * 0.3
w[0].zero_()                                  # zero rows, as att.output / ffn.value start out


def ref_weight_quant(w):                      # the sow-ternary formula, verbatim
    wf = w.detach().float()
    s = 1.0 / wf.abs().mean().clamp_(min=1e-5)
    return ((wf * s).round().clamp_(-1, 1) / s).to(w.dtype)


w_before = w.clone()
code, scale = T.ternary_codes(w, None, "fp32")
check("ternary_codes does not mutate w", torch.equal(w, w_before))
check("codes are exactly {-1,0,+1}", bool(((code == -1) | (code == 0) | (code == 1)).all()))
close(code * scale, ref_weight_quant(w), 1e-6, "effective weight == reference weight_quant (fp32)")
st = T.ternary_stats(w)
check("zero fraction is not 0% (scale not inverted)", st["zero"] > 0.05,
      f"-1={st['neg']:.2%} 0={st['zero']:.2%} +1={st['pos']:.2%}")
check("an all-zero row stays all-zero", bool(((code * scale)[0] == 0).all()))

code_bf, scale_bf = T.ternary_codes(w, BF, "fp32")
check("narrowed fp32-store codes are bf16 and still exactly {-1,0,+1}",
      code_bf.dtype == BF and bool(((code_bf == -1) | (code_bf == 0) | (code_bf == 1)).all()))
close(code_bf * scale_bf, ref_weight_quant(w), 4e-2, "bf16 effective weight ~ reference")

# codes_dtype is STORAGE, not a QAT arm. int8 and the 2-bit packed layout must hand back EXACTLY the
# bits the fp32 code produced, in both compute dtypes -- "close" here would be a bug, and the reason
# exact is possible at all is that the code set is {-1,0,+1}. If this fails, the run you are about to
# trust is training a different model than the fp32-store arms it is being compared against.
for dt_name, dt in (("fp32", None), ("bf16", BF)):
    ref_c, ref_s = T.ternary_codes(w, dt, "fp32")
    w_ref = ref_c * ref_s
    for store in ("int8", "pack2"):
        c, s = T.ternary_codes(w, dt, store)
        v = T.w_eff_of(c, s, dt, store, w.shape)
        check(f"w_eff is BIT-IDENTICAL through store={store} (dt={dt_name})", torch.equal(v, w_ref))

odd = torch.tensor([1.0, -1.0, 0.0, 1.0, -1.0], device=DEV)     # numel 5: the padding path
check("pack2 is 4 codes/byte and survives a tail that is not a multiple of 4",
      T.pack_ternary(odd).numel() == 2 and
      bool(torch.equal(T.unpack_ternary(T.pack_ternary(odd), odd.shape),
                       (odd > 0).float() - (odd < 0).float())))
pk = T.ternary_codes(w, None, "pack2")[0]
check("pack2 costs what it claims in BYTES (torch.sum promotes ints to int64 -- dtype= must be set)",
      pk.dtype == torch.uint8 and pk.numel() * pk.element_size() == (w.numel() + 3) // 4,
      f"{pk.numel() * pk.element_size()} B for {w.numel()} codes "
      f"(fp32 store: {w.numel() * 4} B | int8: {w.numel()} B)")
check("code 0b11 is never emitted (2 of the four 2-bit states stay dead, QUANT.md 2.2)",
      not bool(((T.pack_ternary(code).unsqueeze(1)
                 >> torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=DEV)) & 3 == 3).any()))
check("ternary_stats reads per-element codes, not a packed nibble histogram",
      T.ternary_codes(w, None, "pack2")[0].dtype == torch.uint8 and st["zero"] > 0.05)
check("the default store is int8 -- the fp32 cache was 4 B per ternary weight for nothing",
      T._CODES_DT[0] == "int8")

x = torch.randn(8, 128, device=DEV)
aq = T.activation_quant(x)
check("activation_quant keeps dtype", aq.dtype == x.dtype)
xf = x.float()
s = 127.0 / xf.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
q8 = (xf * s).round_().clamp_(-128, 127)
close(aq, q8 / s, 1e-6, "activation_quant == reference int8 absmax")
check("int8 codes within [-128,127]", bool(q8.abs().max() <= 127))

########################################################################################################
print("\n== 2. backbone_linear == a plain autograd Linear on the STE weight ==")
for dt in (None, BF):
    tag = "bf16" if dt is not None else "fp32"
    Lw = torch.randn(96, 64, device=DEV) * 0.2
    xin = torch.randn(4, 9, 64, device=DEV) * 0.5
    xin = xin.to(dt) if dt is not None else xin
    gx, gw = [t.clone().requires_grad_(True) for t in (xin, Lw)]
    y = T.backbone_linear(gx, gw, bitnet=True, dt=dt, cache=False)
    dgx, dgw = torch.autograd.grad(y.pow(2).sum(), [gx, gw])

    rx, rw = [t.clone().requires_grad_(True) for t in (xin, Lw)]
    wq = rw + (T.weight_quant(rw) - rw).detach()
    if dt is not None:
        wq = wq.to(dt)
    ry = F.linear(rx + (T.activation_quant(rx) - rx).detach(), wq)
    rgx, rgw = torch.autograd.grad(ry.pow(2).sum(), [rx, rw])
    # dw needs a looser bound than the forward/dx: backbone_linear accumulates it in fp32
    # (grad_fp32), while autograd hands back a bf16-rounded dw for the reference. The gap is the
    # REFERENCE's bf16 rounding, not our error -- and it is still ~100x smaller than a wrong
    # STE/scale would be, so the check keeps its bite.
    tol = 4e-2 if dt is not None else 1e-5
    tol_dw = 1e-1 if dt is not None else 1e-5
    close(y, ry, tol, f"{tag}: forward")
    close(dgx, rgx, tol, f"{tag}: dx")
    close(dgw, rgw, tol_dw, f"{tag}: dw")
    check(f"{tag}: gradients finite", finite(dgx) and finite(dgw))

########################################################################################################
print("\n== kernels ==")
cfg = dict(T.CFG)
cfg.update(dict(micro_bsz=4, out_dir=os.path.join(HERE, "out_test")))
os.makedirs(cfg["out_dir"], exist_ok=True)
T.write_and_load_kernels(cfg, cfg["out_dir"], need_fused=True, need_narrow=True)
T.write_and_load_kernels(cfg, cfg["out_dir"], need_fused=False, need_narrow=False)


# Inputs in the regime the model actually lives in: `a` is -kk with kk L2-normalised per head, so
# |sa| <= ||state||, and b = kk*sigmoid(...) is bounded by 1. Random unnormalised a/b makes the
# state blow past the dtype's range and the test would then measure an overflow, not the kernel.
def model_like():
    k0 = torch.randn(B, Tn, C, device=DEV) * 0.3
    kkn = F.normalize(k0.view(B, Tn, H, -1), dim=-1).view(B, Tn, C)
    return k0, -kkn, kkn * torch.rand(B, Tn, C, device=DEV)


H16 = lambda t: t.to(BF)               # the operand the bf16 kernel actually sees
H32 = lambda t: t.to(BF).float()       # the same value, readable by the fp32 kernel

print("\n== 3. decay convention (the bug that made every grad NaN) ==")
r32 = torch.randn(B, Tn, C, device=DEV) * 0.3
k32, a32, b32 = model_like()
v32 = torch.randn(B, Tn, C, device=DEV) * 0.3
raw32 = -6.0 + 9.0 * torch.rand(B, Tn, C, device=DEV)      # w0's real range: [-6, +3]
raw_got = H32(raw32)                                        # what the bf16 kernel is handed
w_sow = -F.softplus(-raw_got) - 0.5                         # the fp32 kernel's convention
y16 = T.run_recurrence(H16(r32), H16(raw32), H16(k32), H16(v32), H16(a32), H16(b32), BF)
y32 = T.run_recurrence(H32(r32), w_sow, H32(k32), H32(v32), H32(a32), H32(b32), None)
check("both recurrence outputs finite", finite(y16) and finite(y32))
close(y16, y32, 2e-1, "bf16 kernel(raw w) == fp32 kernel(w_sow)")
y32_bad = T.run_recurrence(H32(r32), raw_got, H32(k32), H32(v32), H32(a32), H32(b32), None)
check("feeding RAW w to the fp32 kernel is NOT the same (the bug)",
      float((y32_bad - y32).abs().max()) > 1e-3,
      f"max|d|={float((y32_bad - y32).abs().max()):.3e}")

print("\n== 4. bf16 recurrence kernel vs the fp32 kernel (identical inputs) ==")
ins16 = [H16(t).clone().requires_grad_(True) for t in (r32, raw32, k32, v32, a32, b32)]
ins32 = [t.clone().requires_grad_(True)
         for t in (H32(r32), w_sow, H32(k32), H32(v32), H32(a32), H32(b32))]
o16 = T.run_recurrence(*ins16, BF)
o32 = T.run_recurrence(*ins32, None)
close(o16, o32, 2e-1, "forward")
g16 = torch.autograd.grad(o16.float().abs().sum(), ins16)
g32 = torch.autograd.grad(o32.abs().sum(), ins32)
# d/dw is NOT expected to be equal: the bf16 kernel's `w` is the RAW pre-clamp value while the fp32
# kernel's is w_sow = -softplus(-raw) - 0.5, and dw_sow/draw = sigmoid(raw). So the right check is
# the chain-rule one, which is a stronger statement than plain equality would be.
for nm, ia, ib in (("dr", 0, 0), ("dk", 2, 2), ("dv", 3, 3), ("da", 4, 4), ("db", 5, 5)):
    close(g16[ia], g32[ib], 3e-1, f"d/{nm}")
one_minus_sigm = 1.0 - torch.sigmoid(raw_got)
close(g16[1], g32[1] * one_minus_sigm, 4e-1,
      "d/dw matches via the chain rule (x (1 - sigmoid(raw)))")
check("all bf16 recurrence grads finite", all(finite(g) for g in g16))

print("\n== 5. fused kernels vs their obvious eager form ==")
a0 = (torch.randn(C, device=DEV) * 0.1).to(BF)
a12 = (torch.randn(B, Tn, C, device=DEV) * 0.5).to(BF).requires_grad_(True)
ao = T.AGateFn.apply(a0, a12)
close(ao, torch.sigmoid((a0 + a12).float()), 3e-2, "a_gate == sigmoid(a0 + a12)")

v0 = (torch.randn(C, device=DEV) * 0.1).to(BF)
vv = (torch.randn(B, Tn, C, device=DEV) * 0.3).to(BF).requires_grad_(True)
vf = (torch.randn(B, Tn, C, device=DEV) * 0.3).to(BF)
v12 = (torch.randn(B, Tn, C, device=DEV) * 0.5).to(BF).requires_grad_(True)
vo = T.VResGateFn.apply(vv, vf, v0, v12)
ref_v = vv.float() + (vf.float() - vv.float()) * torch.sigmoid((v0 + v12).float())
close(vo, ref_v, 4e-2, "vres_gate == v + (v_first-v)*sigmoid(v0+v12)")
check("vres_gate grads finite",
      all(finite(g) for g in torch.autograd.grad(vo.float().pow(2).sum(), [vv, v12])))

kw = (torch.randn(4 * C, C, device=DEV) * 0.05).to(BF).requires_grad_(True)
vw = (torch.randn(C, 4 * C, device=DEV) * 0.05).to(BF).requires_grad_(True)
xk_ = torch.rand(C, device=DEV).to(BF)
xc2 = (torch.randn(B, Tn, C, device=DEV) * 0.5).to(BF).requires_grad_(True)
co = T.CmixFn.apply(xc2, xk_, kw, vw, False, True, BF)
prevc = torch.zeros_like(xc2)
prevc[:, 1:] = xc2[:, :-1].detach()
mixed = xc2.float() + (prevc.float() - xc2.float()) * xk_.float()
ref_c = F.linear(torch.relu(F.linear(mixed, kw.float())) ** 2, vw.float())
close(co, ref_c, 5e-2, "cmix == relu(mixed@key^T)^2 @ value^T")
check("cmix grads finite",
      all(finite(g) for g in torch.autograd.grad(co.float().pow(2).sum(), [xc2, kw, vw])))

print("\n== 6. fused CE + L2Wrap ==")
rows, V = 37, 512
lg = (torch.randn(rows, V, device=DEV) * 2.0).to(BF).requires_grad_(True)
tg = torch.randint(0, V, (rows,), device=DEV)
loss, maxv = T.L2WrapCeFn.apply(lg, tg)
close(loss, F.cross_entropy(lg.float(), tg, reduction="mean"), 3e-2,
      "kernel loss == F.cross_entropy(mean)")
(g,) = torch.autograd.grad(loss, [lg])
sm = torch.softmax(lg.float(), dim=-1)
ref_g = sm.clone()
ref_g[torch.arange(rows), tg] -= 1.0
ref_g /= rows
am = lg.float().argmax(dim=-1)
ref_g[torch.arange(rows), am] += lg.float().gather(1, am[:, None]).squeeze(1) * 1e-4 / rows
close(g, ref_g, 3e-3, "kernel grad == CE grad + L2Wrap term at the argmax")

print("\n== 7. THE BIG ONE: fused arm vs eager arm, identical weights and batches ==")


def build(dt, fused, seed):
    c = dict(T.CFG)
    c.update(dict(micro_bsz=4, use_fused=fused, bitnet=True, cache_codes=True,
                  resume="none", out_dir=os.path.join(HERE, "out_test")))
    c["compute_dt"] = dt
    c["bf16"] = (dt == BF)
    torch.manual_seed(seed)
    m, _ = T.build_model(c)
    return m.cuda().train(), c


a_eager, cfg_e = build(BF, False, 42)
a_fused, cfg_f = build(BF, True, 42)
a_fused.load_state_dict(a_eager.state_dict())
sampler = T.Sampler(T.find_data_files(cfg_e), cfg_e["ctx_len"], 4, 42, cfg_e["vocab_size"])

ok_loss, ok_grad, worst = True, True, 0.0
for probe in (0, 1, 2):
    x, y = sampler.get_batch(probe, "cuda")
    res = {}
    for tag, m, c in (("eager", a_eager, cfg_e), ("fused", a_fused, cfg_f)):
        m.zero_grad(set_to_none=True)
        T.clear_code_cache()
        hidden = m.forward_features(x, grad_cp=False)
        loss, _ = T.compute_loss(m, hidden, y, c)
        loss.backward()
        res[tag] = (float(loss), {n: (None if p.grad is None else p.grad.detach().clone())
                                  for n, p in m.named_parameters()})
    le, ge = res["eager"]
    lf, gf = res["fused"]
    if abs(le - lf) > 2e-3:
        ok_loss = False
    bad = []
    for n in ge:
        ga, gb = ge[n], gf.get(n)
        if ga is None and gb is None:
            continue
        if (ga is None) != (gb is None):
            bad.append(n)
            continue
        d = float((ga - gb).abs().max()) / max(1e-9, float(ga.abs().max()))
        worst = max(worst, d)
        if d > 0.15 or not finite(gb):
            bad.append(f"{n}({d:.2f})")
    print(f"  batch {probe}: loss eager={le:.6f} fused={lf:.6f} d={abs(le-lf):.2e} | "
          f"worst relative grad diff so far={worst:.3f}")
    if bad:
        ok_grad = False
        print("    divergent grads:", bad[:6])
check("fused and eager agree on the loss", ok_loss)
check("fused and eager agree on every gradient", ok_grad, f"worst relative diff {worst:.3f}")

########################################################################################################
print("\n== 8. embedded kernels are not stale ==")
r = subprocess.run([sys.executable, os.path.join(HERE, "scripts", "embed_kernels.py"), "--check"],
                   capture_output=True, text=True)
check("scripts/embed_kernels.py --check", r.returncode == 0,
      (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else "")

########################################################################################################
print("\n== 9. THE TRAINING FLOW: data order, schedule, resume (the 2026-10-22 fixes) ==")
TMP = tempfile.mkdtemp(prefix="sow_flow_")
CBIN = os.path.join(TMP, "corpus.bin")
NCORP = 50_000
np.arange(1, NCORP + 1, dtype=np.uint16).tofile(CBIN)   # token value == its position + 1
CT, B = 512, 4

s_ep = T.Sampler([CBIN], CT, B, 42, 65536, mode="epoch", holdout=12, eval_windows=5)
# (a) one pass = every window exactly once. The old "random" draw covered 63% of a corpus in the
#     same number of tokens, which is the difference between "1 epoch" and "1 epoch" on a task whose
#     whole point is that every (a,b) fact is seen.
drawn = []
for bi in range(s_ep.pass_len // B):
    drawn += [int(t[0]) - 1 for t in s_ep.get_batch(bi, "cpu")[0].tolist()]
check("epoch sampler: one pass draws exactly pass_len windows", len(drawn) == s_ep.pass_len,
      f"{len(drawn):,} drawn of {s_ep.pass_len:,} windows")
check("epoch sampler: no window twice in a pass", len(set(drawn)) == len(drawn),
      f"{len(set(drawn)):,} unique = {len(set(drawn))/s_ep.pass_len:.1%} coverage")
check("epoch sampler: the corpus is read as aligned windows (multiples of ctx_len)",
      bool((np.diff(sorted(drawn)) % CT == 0).all()))
check("epoch sampler: holdout windows are NEVER trained on",
      not (set(drawn) & set((s_ep.holdout * CT).tolist())),
      f"{len(s_ep.holdout)} held out of {s_ep.wins:,}")
ev = s_ep.eval_select(5)
check("eval_select returns the held-out windows", ev is not None and len(ev) == 5
      and set(ev.tolist()) <= set(s_ep.holdout.tolist()))
xv, yv = s_ep.eval_batch("cpu", ev)
check("eval_batch shapes (x,y) = (n, ctx)", xv.shape == (5, CT) and yv.shape == xv.shape
      and bool((xv[:, 1:] == yv[:, :-1]).all()))

# eval_select hands back an ARRAY. `arr or []` -- the natural thing to write for an optional list --
# raises ValueError on any array with more than one element, and it sat in the startup print where
# only a real run reaches it. These two checks are the first real run paying for that.
s_no = T.Sampler([CBIN], CT, B, 42, 65536, mode="epoch", holdout=0, eval_windows=5)
check("holdout=0 -> eval_select is None and holdout.size is 0 (the two ways the caller learns "
      "there is nothing to score)", s_no.eval_select(5) is None and s_no.holdout.size == 0)
tsrc = open(os.path.join(HERE, "sow_math_train_fp32.py")).read()
check("the [eval] startup line never does `eval_select(...) or []`",
      "eval_select(int(cfg.get('eval_windows') or 0)) or []" not in tsrc
      and "sampler.holdout.size == 0" in tsrc,
      "and the cadence is switched off when there is no holdout, not left to format a None")

s_ra = T.Sampler([CBIN], CT, B, 42, 65536, mode="random")
rng = np.random.default_rng([42, 7])
old_offs = rng.integers(0, NCORP - CT - 1, size=B)
x_new = s_ra.get_batch(7, "cpu")[0].numpy()
x_ref = np.stack([np.arange(int(o), int(o) + CT, dtype=np.int64) + 1 for o in old_offs])
check("random sampler still reproduces the pre-fix batches bit-for-bit",
      np.array_equal(x_new, x_ref), "so the old arms stay comparable")

r0 = s_ep.get_batch(0, "cpu", 0, 2)[0][:, 0].tolist()
r1 = s_ep.get_batch(0, "cpu", 1, 2)[0][:, 0].tolist()
check("epoch sampler: two ranks take disjoint slices of the same pass",
      not (set(r0) & set(r1)), f"{len(r0)}+{len(r1)} windows")

# (b) the schedule runs on tokens now, so a resume that changes the batch shape cannot kink it.
sc = dict(T.CFG, warmup_steps=267, lr_init=6e-4, lr_final=6e-5, exit_tokens=145_479_034,
          warmup_tokens=0)
tps = 6144


def lr_pre_fix(step):                    # the implementation before the fix, verbatim
    lr = 6e-4
    wt = 267 * tps
    pr = max(0.0, min(1.0, (step * tps - wt) / max(1, 145_479_034 - wt)))
    f = 6e-5 / 6e-4
    lr = 6e-4 * ((0.5 + f / 2) + (0.5 - f / 2) * math.cos(math.pi * pr))
    return lr * (0.01 + 0.99 * step / 267) if step < 267 else lr


worst = max(abs(T.lr_at(k, k * tps, sc, tps) - lr_pre_fix(k)) / lr_pre_fix(k)
            for k in range(0, 23_679, 11))
check("token-based lr == the old step-based lr when the batch shape is fixed", worst < 1e-12,
      f"worst relative diff {worst:.2e} (a default run is unchanged)")
check("lr endpoints", abs(T.lr_at(0, 0, sc, tps) - 6e-6) < 1e-9
      and abs(T.lr_at(23_678, 145_479_034, sc, tps) - 6e-5) < 1e-9,
      f"{T.lr_at(0,0,sc,tps):.2e} -> {T.lr_at(23678,145479034,sc,tps):.2e}")
check("warmup_tokens pins the ramp across a batch-shape change",
      T.warmup_tokens_of(dict(sc, warmup_tokens=1_640_448), 12_288) == 1_640_448
      and T.warmup_tokens_of(sc, 12_288) == 267 * 12_288,
      f"pinned 1,640,448 vs derived {T.warmup_tokens_of(sc, 12288):,} at 2 GPUs")

# (c) a skipped (non-finite) step must not be charged to the data budget
src = open(os.path.join(HERE, "sow_math_train_fp32.py")).read()
# Anchored with the leading newline so the search matches an EXACT 8-space indent: "        if bad:"
# is also a substring of the 12-space `if bad:` inside the micro-batch loop, and "opt.step()" occurs
# (deeply indented) in the bench too. A slice that starts at the wrong one silently tests nothing.
body = src[src.index("\n        if bad:"):src.index("\n        opt.step()")]
check("skip branch advances step but NOT tokens_seen",
      "tokens_seen += tokens_per_step" not in body and "step += 1" in body,
      f"slice is {len(body)} chars")

# (d) resume: prev fallback + the cfg guard that reads the cfg the checkpoint already carried
ck_dir = os.path.join(TMP, "ck")
os.makedirs(ck_dir, exist_ok=True)
c_auto = dict(T.CFG, smoke=False, resume="", out_dir=ck_dir)
check("no checkpoint at all -> None on a smoke run",
      T.find_resume_ckpt(dict(c_auto, smoke=True), os.path.join(TMP, "empty")) is None)
open(os.path.join(ck_dir, "ckpt_prev.pt"), "w").write("x")
check("find_resume_ckpt falls back to ckpt_prev.pt",
      os.path.basename(T.find_resume_ckpt(c_auto, ck_dir) or "") == "ckpt_prev.pt")
try:
    T.check_resume_cfg(dict(T.CFG), dict(T.CFG, n_layer=999), tps)
    fatal_ok = False
except SystemExit:
    fatal_ok = True
check("resume cfg guard is FATAL on a different model/data order", fatal_ok)
check("resume cfg guard WARNS (not exits) on a batch-shape change",
      len(T.check_resume_cfg(dict(T.CFG), dict(T.CFG, micro_bsz=8), tps)) == 1)

if torch.cuda.is_available():
    cc = dict(T.CFG, n_layer=2, n_embd=64, smoke=True)
    T.resolve_dtype(cc)
    mm, _ = T.build_model(cc)
    mm = mm.cuda()
    oo = T.build_optimizer(mm, cc)
    ckp = os.path.join(TMP, "rt")
    os.makedirs(ckp, exist_ok=True)
    T.save_ckpt(ckp, mm, oo, 7, 1234, cc)
    # find_resume_ckpt globs /kaggle/input on this machine; load the file it just wrote directly.
    sd = torch.load(os.path.join(ckp, "ckpt_latest.pt"), map_location="cpu", weights_only=True)
    check("checkpoint reloads with weights_only=True (no pickle = no code execution from an "
          "attached dataset)", sd["step"] == 7 and sd["tokens_seen"] == 1234
          and "cfg" in sd and "model" in sd)
    check("checkpoint cfg carries no credential",
          not any(k in sd["cfg"] for k in T._SECRET_KEYS))

########################################################################################################
print("\n== 10. THE VOCAB MAP: compact id remap, and the inline loader ===")
# emb+head are 2*V*C; the map shrinks V to the ids the corpus uses. The remap lives in ONE place
# (Sampler._load) while training, so this is the test that keeps that single place honest -- and that
# the trainer's INLINE loader (a Kaggle script kernel is one file, it cannot import the module) agrees
# with sow_math_vocab.py.
import sow_math_vocab as V
VBIN = os.path.join(TMP, "vcorpus.bin")
VCT = 16
# scattered ids on purpose: this is exactly why "shrink to max_id+1" is not the same as compacting
_vused = np.array([0, 1, 2, 5, 300, 40000, 41693], dtype=np.uint16)
_varr = np.resize(_vused, 64).astype(np.uint16)          # 64 tokens >= 2 windows of VCT
_varr.tofile(VBIN)

_vfwd = np.full(65536, len(_vused), dtype=np.int64)      # UNK = len(used)
_vfwd[_vused] = np.arange(len(_vused), dtype=np.int64)
_vinv = np.array(list(_vused) + [0], dtype=np.int64)     # UNK decodes as 0 = end-of-doc
VMAP = os.path.join(TMP, "vocab_map.npz")
V.save_vocab_map(VMAP, "compact", len(_vused) + 1, int(_vused.max()), len(_vused), len(_varr),
                 [VBIN], "notarealsha", fwd=_vfwd, inv=_vinv)
m_mod = V.load_vocab_map(VMAP, [VBIN])
m_inl = T.load_vocab_map(VMAP, [VBIN])
check("the trainer's inline loader and sow_math_vocab agree (fwd/inv/vocab_size identical)",
      m_mod["vocab_size"] == m_inl["vocab_size"] and np.array_equal(m_mod["fwd"], m_inl["fwd"])
      and np.array_equal(m_mod["inv"], m_inl["inv"]) and m_mod["sha1"] == m_inl["sha1"],
      f"vocab_size={m_inl['vocab_size']}")

check("compact fwd/inv round-trip on every used id, and unused ids land on UNK",
      all(int(_vinv[int(_vfwd[i])]) == int(i) for i in _vused)
      and int(_vfwd[12345]) == len(_vused) and int(_vinv[-1]) == 0)

# wrong corpus -> FATAL. A map that renumbers the wrong ids would train perfectly happily.
_other = os.path.join(TMP, "other.bin")
np.zeros(8, dtype=np.uint16).tofile(_other)
try:
    T.load_vocab_map(VMAP, [_other])
    _fatal = False
except SystemExit:
    _fatal = True
check("a map from a different corpus is FATAL, not silently applied", _fatal)

s_vm = T.Sampler([VBIN], VCT, 4, 42, m_inl["vocab_size"], mode="epoch", vocab_map=m_inl)
xv, yv = s_vm.eval_batch("cpu", np.array([0]))
check("Sampler._load remaps the RAW ids through fwd (x AND y come from the same buffer)",
      np.array_equal(xv[0].numpy(), _vfwd[_varr[:VCT].astype(np.int64)])
      and np.array_equal(yv[0].numpy(), _vfwd[_varr[1:VCT + 1].astype(np.int64)]),
      f"x0={xv[0, :4].tolist()}")

# prefix mode: nothing is renumbered, the ids pass through
s_pf = T.Sampler([VBIN], VCT, 4, 42, int(_vused.max()) + 1, mode="epoch",
                 vocab_map={"mode": "prefix", "vocab_size": int(_vused.max()) + 1, "fwd": None})
check("prefix mode leaves the ids untouched (fwd is None, no remap)",
      s_pf.fwd is None and np.array_equal(s_pf.eval_batch("cpu", np.array([0]))[0][0].numpy(),
                                          _varr[:VCT].astype(np.int64)))

# the resume guard must catch a DIFFERENT map even when vocab_size happens to match
try:
    T.check_resume_cfg(dict(T.CFG, vocab_map_sha="a"), dict(T.CFG, vocab_map_sha="b"), tps)
    _fatal = False
except SystemExit:
    _fatal = True
check("resume cfg guard is FATAL on a different vocab_map_sha", _fatal)

########################################################################################################
print("\n== 11. ZeRO-1: sharding the AdamW state must not change a single bit ==")
# zero_opt shards the 8 B/param of AdamW state across the ranks of an nproc>1 run. The claim under
# test is losslessness: a parameter's owner applies the identical all-reduced gradient through the
# same torch AdamW, so a sharded step equals an unsharded step bit-for-bit, and the checkpoint stays
# the plain-AdamW format. Two shards over ONE replica stand in for two ranks on one process.

# the partition is pure and deterministic -- every rank must derive the same answer from the same
# named_parameters order, or the ranks shard different parameters and drift apart.
_ps = [torch.zeros(n) for n in (1, 7, 768 * 768, 3, 768 * 3072, 64, 221 * 768)]
for _w in (1, 2, 3, 4):
    _ow = T._shard_owners(_ps, _w)
    check(f"_shard_owners(world={_w}): total, deterministic, every rank used",
          len(_ow) == len(_ps) and all(0 <= o < _w for o in _ow) and _ow == T._shard_owners(_ps, _w)
          and set(_ow) == set(range(_w)), f"owners={_ow}")
_tot = sum(p.numel() for p in _ps)
_share = [sum(p.numel() for p, o in zip(_ps, T._shard_owners(_ps, 2)) if o == r) for r in (0, 1)]
check("shard balance is by numel, not by param index (the matrices differ >100x)",
      max(_share) <= _tot / 2 + max(p.numel() for p in _ps), f"{_share[0]:,} vs {_share[1]:,}")
check("world=1 shards nothing (owner 0 for every param)", set(T._shard_owners(_ps, 1)) == {0})

# the planner's static term drops by exactly the sharded AdamW state, and is untouched otherwise
_big = dict(T.CFG, n_layer=12, n_embd=768, vocab_size=65536, nproc=2)
_P = T.n_params(12, 768, 65536)
check("planner: zero_opt shaves exactly 8/nproc B/param off the static term",
      abs((T.predict_peak_gb(dict(_big, zero_opt=True)) - T.predict_peak_gb(dict(_big, zero_opt=False)))
          + (8.0 / 2) * _P / 1e9) < 1e-9, f"P={_P:,}")
check("planner: zero_opt is a no-op at nproc=1 (there is nothing to shard)",
      T.predict_peak_gb(dict(_big, zero_opt=True, nproc=1))
      == T.predict_peak_gb(dict(_big, zero_opt=False, nproc=1)))
check("planner: zero_opt is a no-op when the flag is off",
      T.predict_peak_gb(dict(_big, zero_opt=False)) == T.predict_peak_gb(dict(_big)))


class _Tiny(torch.nn.Module):
    """The parameter NAMES _optim_groups buckets on (att.w0 / 2-D .weight / rest), no CUDA, no kernel."""
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(221, 64)
        self.head = torch.nn.Linear(64, 221, bias=False)
        self.att = torch.nn.Module()
        self.att.w0 = torch.nn.Parameter(torch.zeros(64, 64))
        self.att.r_k = torch.nn.Parameter(torch.zeros(64))
        self.ln = torch.nn.LayerNorm(64)


_cz = dict(T.CFG, lr_init=6e-4, weight_decay=0.1)
torch.manual_seed(1)
_mA = _Tiny()
torch.manual_seed(1)
_mB = _Tiny()
_named = list(_mA.named_parameters())


def _set_grads(m):
    g = torch.Generator().manual_seed(7)
    for _, p in m.named_parameters():
        p.grad = torch.randn(p.shape, generator=g) * 1e-3


# plain: one AdamW over the whole model
_set_grads(_mA)
_plain = torch.optim.AdamW(T._optim_groups(list(_mA.named_parameters()), _cz), lr=_cz["lr_init"],
                           betas=(_cz["beta1"], _cz["beta2"]), eps=_cz["adam_eps"], weight_decay=0.0)
_plain.step()

# sharded: rank 0 owns half the params, rank 1 the other half; no broadcast needed on one process
_set_grads(_mB)
_s0 = T.ShardedOptimizer(_mB, _cz, 0, 2)
_s1 = T.ShardedOptimizer(_mB, _cz, 1, 2)
_s0.local_opt.step()
_s1.local_opt.step()
_worst = max(float((pa.detach() - pb.detach()).abs().max())
             for (_, pa), (_, pb) in zip(_mA.named_parameters(), _mB.named_parameters()))
check("ZeRO-1 step == plain AdamW step, bit-for-bit (same grads, model split over 2 shards)",
      _worst == 0.0, f"max|d|={_worst:.3e}")

_dp = _plain.state_dict()
_merged = {}
for _part in (_s0._local_state(), _s1._local_state()):
    _merged.update(_part)
check("the two shards cover the whole state and merge into the plain optimizer's dict (same keys)",
      set(_merged) == set(_dp["state"]))
check("gathered shard tensors are equal to the plain optimizer's, entry for entry",
      all(sorted(_merged[k]) == sorted(_dp["state"][k]) for k in _merged)
      and all(torch.equal(_merged[k][f], _dp["state"][k][f]) for k in _merged for f in _merged[k]))
check("gathered param_groups == a plain AdamW's (index lists + my_lr_scale intact)",
      _s0._full_param_groups() == _dp["param_groups"])

# resume in both directions: a shard reads a full (unsharded) dict and keeps exactly its own params
_s2 = T.ShardedOptimizer(_mB, _cz, 0, 2)
_s2.load_state_dict(_dp)
check("load_state_dict: a shard takes exactly its own params' state from a full dict",
      set(_s2.local_opt.state_dict()["state"]) == set(range(len(_s2._g2l))) and len(_s2._g2l) > 0)

# zero_grad must clear the UNOWNED gradients too: backward writes all of them and clip reads all
_s0.zero_grad(set_to_none=True)
check("ShardedOptimizer.zero_grad clears ALL grads (clip_grad_norm_ reads the whole set)",
      all(p.grad is None for p in _mB.parameters()))

# state_dict() itself is collective, so it must refuse rather than silently do the wrong thing
try:
    _s0.state_dict()
    _raised = False
except RuntimeError:
    _raised = True
check("ShardedOptimizer.state_dict() refuses (the caller must use gathered_state_dict)", _raised)

# build_optimizer must hand back a PLAIN AdamW unless zero_opt AND nproc>1 (default byte-for-byte)
try:
    T.RANK, T.WORLD = 0, 1
    check("build_optimizer stays a plain torch AdamW at world=1",
          type(T.build_optimizer(_mA, dict(_cz, zero_opt=True))).__name__ == "AdamW")
    check("build_optimizer stays a plain AdamW when zero_opt is off at world=2",
          type(T.build_optimizer(_mA, dict(_cz, zero_opt=False))).__name__ == "AdamW")
    T.RANK, T.WORLD = 0, 2
    check("build_optimizer returns the sharded optimizer for zero_opt at world=2",
          isinstance(T.build_optimizer(_mA, dict(_cz, zero_opt=True)), T.ShardedOptimizer))
finally:
    T.RANK, T.WORLD = 0, 1

check("zero_opt is a WARN key on resume, not FATAL (sharding is lossless)",
      "zero_opt" in T._GUARD_WARN and "zero_opt" not in T._GUARD_FATAL)
check("run_bench sweeps grad_cp and zero_opt (the (a)+(c) grid) and prints both columns",
      "bench_grad_cp" in tsrc and "bench_zero_opt" in tsrc
      and "grad_cp={int(gc)}" in tsrc and "zero_opt={int(zo)}" in tsrc)
check("print_plan has a micro_bsz x grad_cp fit grid driven by plan_bsz",
      "fit grid" in tsrc and "plan_bsz" in tsrc)

########################################################################################################
print("\n== 12. comms bucketing, gradient accumulation, tf32, corpus preload ==")
# Three of the four things here are PLUMBING tests: a flat buffer + slices is faster than ~400 small
# collectives, but an off-by-one offset silently sends parameter A's gradient into parameter B, and a
# collective that one rank does not make is a HANG on NCCL, not a wrong number. So each is checked
# against an explicit per-parameter / per-rank reference, and the sequence of collectives is asserted
# to be the same on both ranks. The peer rank is emulated in this process (torch.distributed is
# attribute-patched -- `import torch.distributed as x` resolves via getattr on the torch module).
import threading
import types as _types


def _patch_dist(fake):
    real = torch.distributed
    torch.distributed = fake
    return real


class _GradPeer:
    ReduceOp = _types.SimpleNamespace(SUM="sum", MAX="max")

    def __init__(self, peer_by_id, disagree=False):
        self.peer, self.disagree, self.calls, self.k = peer_by_id, disagree, [], 0

    def all_gather(self, outs, t):
        for i, o in enumerate(outs):
            o.copy_(t if (i == 0 or not self.disagree) else t - 1)

    def all_reduce(self, t, op=None):
        ps, views, numel = T._GRAD_BUCKETS[self.k]
        assert op is self.ReduceOp.SUM and t.dtype == torch.float32
        assert t.numel() == numel and sum(p.numel() for p in ps) == numel, "bucket size drift"
        for v, p in zip(views, ps):
            v.add_(self.peer[id(p)])          # the peer's contribution FOR THIS PARAMETER
        self.calls.append(numel)
        self.k += 1


torch.manual_seed(3)
_mG = _Tiny()
_g0 = {n: torch.randn(p.shape, generator=torch.Generator().manual_seed(11)) * 1e-3
       for n, p in _mG.named_parameters()}
_g1 = {n: torch.randn(p.shape, generator=torch.Generator().manual_seed(12)) * 1e-3
       for n, p in _mG.named_parameters()}
params = [p for _, p in _mG.named_parameters()]
ids = {id(p): n for n, p in _mG.named_parameters()}
peer_by_id = {id(p): _g1[n].clone() for n, p in _mG.named_parameters()}
_exp = {n: (_g0[n] + _g1[n]) / 2 for n in _g0}


def _reset_grads():
    """Every run must start from rank 0's OWN gradient -- the previous run wrote the mean back into
    p.grad, and averaging an average is a number this test would happily agree with."""
    for n, p in _mG.named_parameters():
        p.grad = _g0[n].clone()


_reset_grads()

_old_world, _old_bytes = T.WORLD, T._GRAD_BUCKET_BYTES[0]
try:
    T.WORLD = 2
    # (1) one bucket for everything at the default 32 MB: ONE collective for ~400 parameters.
    T._GRAD_LIST = T._GRAD_BUCKETS = T._GRAD_SCRATCH = None
    T._GRAD_BUCKET_BYTES[0] = 32 << 20
    fake = _GradPeer(peer_by_id)
    real = _patch_dist(fake)
    try:
        n_red = T.all_reduce_grads(params, "cpu", 2)
    finally:
        torch.distributed = real
    check("bucketed all-reduce: 1 collective for every param at the default 32 MB bucket",
          len(fake.calls) == 1 and n_red == len(params), f"{len(fake.calls)} collectives / {n_red} params")
    check("each parameter's grad == (mine + the peer's)/2, BIT-FOR-BIT",
          all(torch.equal(p.grad, _exp[ids[id(p)]]) for p in params))

    # (2) a bucket far SMALLER than the model: parameters get split across several collectives, and
    #     the slice boundaries now fall in the middle of the buffer -- where an off-by-one offset
    #     would send one parameter's gradient into the next. (1 KB cap = 256 floats: the 14k-element
    #     emb/head/w0 each take a bucket of their own, the four small vectors share one.)
    _reset_grads()
    T._GRAD_LIST = T._GRAD_BUCKETS = T._GRAD_SCRATCH = None
    T._GRAD_BUCKET_BYTES[0] = 1 << 10
    fake2 = _GradPeer(peer_by_id)
    real = _patch_dist(fake2)
    try:
        T.all_reduce_grads(params, "cpu", 2)
    finally:
        torch.distributed = real
    check("1 KB bucket: several collectives, still the SAME bit-exact result per parameter",
          1 < len(fake2.calls) <= len(params)
          and all(torch.equal(p.grad, _exp[ids[id(p)]]) for p in params),
          f"{len(fake2.calls)} collectives for {len(params)} params")
    check("the buckets are SLICES of one scratch, not a persistent buffer each (VRAM: a per-bucket "
          "copy would cost P*4 B and cancel what zero_opt saves)",
          len(T._GRAD_BUCKETS) > 1 and T._GRAD_SCRATCH.numel() == max(b[2] for b in T._GRAD_BUCKETS)
          and len({id(v.untyped_storage()) for b in T._GRAD_BUCKETS for v in b[1]}) == 1,
          f"{len(T._GRAD_BUCKETS)} buckets over one {T._GRAD_SCRATCH.numel() * 4} B buffer")

    # (3) the ranks must agree on WHICH parameters have a gradient. If one rank reduces 5 and the
    #     other 4, the next all_reduce is a mismatched collective -- a hang. So it is FATAL, loudly.
    T._GRAD_LIST = T._GRAD_BUCKETS = T._GRAD_SCRATCH = None
    params[-1].grad = None
    real = _patch_dist(_GradPeer(peer_by_id, disagree=True))
    _fatal = False
    try:
        try:
            T.all_reduce_grads(params[:-1], "cpu", 2)
        except SystemExit:
            _fatal = True
    finally:
        torch.distributed = real
    check("a rank that disagrees about the grad count exits instead of hanging the group", _fatal)
    params[-1].grad = _g0[ids[id(params[-1])]].clone()

    # (4) WHY `reset_grad_buckets()` EXISTS. The layout is frozen on the first step on purpose, so a
    #     bench that only changes `_GRAD_BUCKET_BYTES` keeps reducing with the FIRST arm's buckets --
    #     and would print a bucket-vs-per-param win from two runs that did the identical thing. This is
    #     the silent bug the new axis could have shipped with, so both halves are asserted: no reset
    #     means no change, and reset means one collective per parameter AND still bit-exact.
    _reset_grads()
    T._GRAD_BUCKET_BYTES[0] = 32 << 20
    T.reset_grad_buckets()
    f_r = _GradPeer(peer_by_id)
    real = _patch_dist(f_r)
    try:
        T.all_reduce_grads(params, "cpu", 2)
    finally:
        torch.distributed = real
    T._GRAD_BUCKET_BYTES[0] = 0                     # what bench_grad_bucket_mb=0 arms -- no reset yet
    f_nr = _GradPeer(peer_by_id)
    real = _patch_dist(f_nr)
    try:
        T.all_reduce_grads(params, "cpu", 2)
    finally:
        torch.distributed = real
    check("changing the cap WITHOUT reset_grad_buckets() changes nothing (the frozen layout is real)",
          len(f_r.calls) == 1 and len(f_nr.calls) == 1, f"{len(f_r.calls)} then {len(f_nr.calls)} collective(s)")

    _reset_grads()
    T.reset_grad_buckets()
    f_rp = _GradPeer(peer_by_id)
    real = _patch_dist(f_rp)
    try:
        T.all_reduce_grads(params, "cpu", 2)
    finally:
        torch.distributed = real
    check("reset_grad_buckets() + cap 0 = one collective PER parameter, and the grads stay BIT-EXACT",
          len(f_rp.calls) == len(params)
          and all(torch.equal(p.grad, _exp[ids[id(p)]]) for p in params),
          f"{len(f_rp.calls)} collectives for {len(params)} params, scratch {T._GRAD_SCRATCH.numel() * 4} B")
    check("the per-param layout shrinks the scratch to the LARGEST parameter (that is the cost side "
          "of the pre-bucket arm, not a free baseline)",
          T._GRAD_SCRATCH.numel() == max(p.numel() for p in params),
          f"{T._GRAD_SCRATCH.numel() * 4} B vs {sum(p.numel() for p in params) * 4} B for the whole set")
finally:
    T.WORLD, T._GRAD_BUCKET_BYTES[0] = _old_world, _old_bytes
    T._GRAD_LIST = T._GRAD_BUCKETS = T._GRAD_SCRATCH = None

_bk = T._flat_buckets([torch.nn.Parameter(torch.zeros(n)) for n in (2, 2, 5)], 4 * 4)
check("_flat_buckets fills to the cap, keeps params WHOLE and keeps their order",
      [[p.numel() for p in x] for x in _bk] == [[2, 2], [5]],
      f"{[[p.numel() for p in x] for x in _bk]} (a 5-element param over the 4-cap stays alone)")
check("_flat_buckets(cap=0) puts EVERY parameter in a bucket of its own -- that is precisely the "
      "pre-bucket loop the bench's `per-param` arm has to reproduce",
      [[p.numel() for p in x] for x in T._flat_buckets(
          [torch.nn.Parameter(torch.zeros(n)) for n in (2, 2, 5)], 0)] == [[2], [2], [5]])

# The bench axis is static-checked because the arm body is only reachable with 2 GPUs: a wrong ORDER
# (reset before setting the cap) is invisible on one card and silently measures nothing on two.
_capi = tsrc.index("_GRAD_BUCKET_BYTES[0] = max(1 << 20, bk << 20) if bk else 0")
check("bench_grad_bucket_mb is a real CFG key defaulting to \"\" (an unset axis = the old bench, "
      "byte for byte)", 'bench_grad_bucket_mb=""' in tsrc)
check("the bench arm sets the cap and THEN drops the layout, before the timed loop",
      _capi != -1 and "reset_grad_buckets()" in tsrc[_capi:_capi + 400]
      and tsrc.index("reset_grad_buckets()", _capi) < tsrc.index("torch.cuda.synchronize(rank)", _capi),
      f"cap @{_capi}")
check("the bucket axis collapses to one point at nproc=1 and SAYS SO (no silent single-arm bench)",
      "changes nothing at nproc=1" in tsrc and "bk_opts = bk_opts[:1]" in tsrc)
check("a per-param arm is labelled `per-param`, not `0MB` (0 MB would read like a bug in the cap)",
      'bklab = lambda k: "per-param" if not k else f"{k}MB"' in tsrc)
check("no other comparison prints the raw cap (only the bucket-vs-per-param line may, where k>0 "
      "is what gates it)", tsrc.count('bucket={k}MB') == 1, f"{tsrc.count('bucket={k}MB')} line(s)")
check("the bucket delta is computed from ms/step, not from the rounded kt/s column",
      "r0[1]/v[1]-1" in tsrc and "kt/s (from ms)" in tsrc)
check("train() also re-decides the layout for THIS model, so the first real step cannot inherit a bench layout",
      tsrc.count("reset_grad_buckets()") >= 3)


class _BcastHub:
    def __init__(self):
        self.cv, self.buf = threading.Condition(), {}


class _BcastRank:
    """One rank's view of `dist.broadcast`, blocking like the real thing: the receiver waits on a
    condition until the owner publishes the SAME call index.

    Sequential steps in this process cannot emulate that -- rank 0 copies the scratch back into
    `p.data` before rank 1 has published, so rank 0's unowned parameters would stay stale and the test
    would measure the emulation instead of the code. So both `step()`s run as threads. The wait has a
    TIMEOUT rather than hanging the suite: a ranks-disagree collective sequence is exactly the failure
    bucketing could introduce, and on NCCL it is a hang, so failing loudly here is the honest mirror."""
    ReduceOp = _types.SimpleNamespace(SUM="sum", MAX="max")

    def __init__(self, rank, hub):
        self.rank, self.hub, self.k = rank, hub, 0

    def broadcast(self, t, src=0):
        key = self.k
        with self.hub.cv:
            if src == self.rank:
                self.hub.buf[key] = t.clone()
                self.hub.cv.notify_all()
            else:
                if not self.hub.cv.wait_for(lambda: key in self.hub.buf, timeout=60):
                    raise AssertionError(
                        f"rank {self.rank} never saw rank {src}'s broadcast #{key} -- the two ranks "
                        f"do not make the same collective sequence (on NCCL this is a hang)")
                t.copy_(self.hub.buf[key])
        self.k += 1


class _Router:
    """`torch.distributed` is patched once for the whole process, so the fake has to find out which
    rank is calling -- that is the thread."""
    ReduceOp = _types.SimpleNamespace(SUM="sum", MAX="max")

    def __init__(self, by_name):
        self.by_name = by_name

    def _me(self):
        return self.by_name[threading.current_thread().name]

    def broadcast(self, t, src=0):
        return self._me().broadcast(t, src)


_cz2 = dict(T.CFG, lr_init=6e-4, weight_decay=0.1)
torch.manual_seed(1); _mP = _Tiny()      # three replicas of the SAME init and the SAME grads:
torch.manual_seed(1); _m0 = _Tiny()      # one stepped plain, two stepped as shards of each other
torch.manual_seed(1); _m1 = _Tiny()


def _set_grads2(m):
    g = torch.Generator().manual_seed(7)
    for _, p in m.named_parameters():
        p.grad = torch.randn(p.shape, generator=g) * 1e-3


for _m in (_mP, _m0, _m1):
    _set_grads2(_m)
_plain2 = torch.optim.AdamW(T._optim_groups(list(_mP.named_parameters()), _cz2), lr=_cz2["lr_init"],
                           betas=(_cz2["beta1"], _cz2["beta2"]), eps=_cz2["adam_eps"], weight_decay=0.0)
_plain2.step()

_hub = _BcastHub()
_f0, _f1 = _BcastRank(0, _hub), _BcastRank(1, _hub)
_sA, _sB = T.ShardedOptimizer(_m0, _cz2, 0, 2), T.ShardedOptimizer(_m1, _cz2, 1, 2)
T._GRAD_BUCKET_BYTES[0] = 1 << 10                       # force several broadcast buckets
_err = {}


def _go(so, name):
    try:
        so.step()
    except BaseException as e:                      # a thread that raises must not fail silently
        _err[name] = e


_real = _patch_dist(_Router({"r0": _f0, "r1": _f1}))
try:
    _ths = [threading.Thread(target=_go, args=(_sA, "r0"), name="r0"),
            threading.Thread(target=_go, args=(_sB, "r1"), name="r1")]
    for _t in _ths:
        _t.start()
    for _t in _ths:
        _t.join(timeout=120)
finally:
    torch.distributed = _real
    T._GRAD_BUCKET_BYTES[0] = _old_bytes
check("the two sharded steps ran without raising", not _err, str(_err.get("r0") or _err.get("r1") or "")[:160])
check("ZeRO-1 broadcast: both ranks made the SAME number of collectives (no hang possible)",
      _f0.k == _f1.k and _f0.k == len(_hub.buf) and _f0.k > 1,
      f"{_f0.k} broadcasts/rank, {len(_hub.buf)} payloads")
_d0 = max(float((pa.detach() - pb.detach()).abs().max())
          for (_, pa), (_, pb) in zip(_mP.named_parameters(), _m0.named_parameters()))
_d1 = max(float((pa.detach() - pb.detach()).abs().max())
          for (_, pa), (_, pb) in zip(_mP.named_parameters(), _m1.named_parameters()))
check("ShardedOptimizer.step() == one plain AdamW step, bit-for-bit, on BOTH ranks",
      _d0 == 0.0 and _d1 == 0.0, f"max|d| rank0={_d0:.3e} rank1={_d1:.3e}")

# ---- gradient accumulation: N micro-batches must equal one N-times-larger step ----
cc_a = dict(T.CFG, n_layer=2, n_embd=64, smoke=True, dtype="fp32", use_fused=False,
            ctx_len=64, micro_bsz=2, out_dir=os.path.join(HERE, "out_test"))
T.resolve_dtype(cc_a)
torch.manual_seed(5)
_mA2, _ = T.build_model(cc_a)
_mA2 = _mA2.to(DEV).train()
s_a = T.Sampler([CBIN], 64, 2, 42, cc_a["vocab_size"], mode="epoch", holdout=0, eval_windows=0)
xb0, yb0 = s_a.get_batch(0, DEV)                        # micro_bsz=2, cursor 0
xb1, yb1 = s_a.get_batch(1, DEV)                        # cursor 1 = the NEXT windows in the stream
s_a.micro_bsz = 4
xbig, ybig = s_a.get_batch(0, DEV)                      # one step of 4 over the same 4 windows
check("accum: micro cursors base*accum+ia read EXACTLY the same windows as the big batch",
      torch.equal(torch.cat([xb0, xb1]), xbig) and torch.equal(torch.cat([yb0, yb1]), ybig))


def _step_grads(x0, y0, x1=None, y1=None):
    T.clear_code_cache()
    _mA2.zero_grad(set_to_none=True)
    acc = 1 if x1 is None else 2
    xs = (x0,) if x1 is None else (x0, x1)
    ys = (y0,) if y1 is None else (y0, y1)
    tot = 0.0
    for xa, ya in zip(xs, ys):
        hidden = _mA2.forward_features(xa, grad_cp=False)
        loss, rep = T.compute_loss(_mA2, hidden, ya, cc_a)
        (loss / acc).backward()
        tot += float(rep.detach())
    # None stays None: blocks.0.att.v1/v2/v0 never get a gradient (layer 0 sets v_first = v and skips
    # the value-residual gate), exactly as in the full model -- see all_reduce_grads' docstring.
    return ({n: (None if p.grad is None else p.grad.detach().clone())
             for n, p in _mA2.named_parameters()}, tot / acc)


g_big, l_big = _step_grads(xbig, ybig)
g_acc, l_acc = _step_grads(xb0, yb0, xb1, yb1)
check("accum and the big batch leave the SAME parameters without a gradient",
      {n for n, g in g_big.items() if g is None} == {n for n, g in g_acc.items() if g is None},
      f"{sum(1 for g in g_big.values() if g is None)} of {len(g_big)} have no grad")
_rel = max(float((g_acc[n] - g_big[n]).abs().max()) / max(1e-12, float(g_big[n].abs().max()))
           for n in g_big if g_big[n] is not None)
check("accum=2 grads == one step at micro_bsz*2 (batch mean, not a doubled gradient)", _rel < 5e-3,
      f"worst relative diff {_rel:.2e} (a missed /accum would read ~1.0)")
check("accum=2 reported loss == the big-batch loss", abs(l_acc - l_big) < 5e-3,
      f"{l_acc:.5f} vs {l_big:.5f}")
s_a.micro_bsz = 2

_fl = tsrc[tsrc.index("\n        for ia in range(accum):"):tsrc.index("\n        if not bad:")]
check("the train loop divides by accum and draws base*accum+ia (not the same batch twice)",
      "(loss / accum).backward()" in _fl and "base * accum + ia" in _fl and "range(accum)" in _fl)
check("accum_steps is in tokens_per_step, so warmup/exit tokens need no re-pinning",
      'cfg["ctx_len"] * cfg["micro_bsz"] * world * accum' in tsrc)
check("accum_steps is a WARN key on resume and the guard counts it in tokens_per_step",
      "accum_steps" in T._GUARD_WARN and 'saved.get("accum_steps", 1)' in tsrc)
check("a checkpoint from before the knob does not raise a bogus change-note",
      "k in saved and saved.get(k) != cfg.get(k)" in tsrc)
check("the reported loss averages the micro-batches instead of echoing the last one",
      "lv = loss_sum / accum" in tsrc)
check("bench sweeps accum and compares it against the same global batch",
      "bench_accum" in tsrc and "accum={ac}" in tsrc and "vs plain bsz=" in tsrc)

# ---- tf32 ----
_old_tf32 = torch.backends.cuda.matmul.allow_tf32
try:
    check("tf32 defaults OFF (it is not the fp32 reference arithmetic)", T.CFG["tf32"] is False)
    on_a = T.apply_tf32(dict(T.CFG, dtype="fp32", compute_dt=None, tf32=True))
    check("tf32=True on the fp32 arm sets torch.backends.cuda.matmul.allow_tf32",
          on_a is True and torch.backends.cuda.matmul.allow_tf32 is True)
    on_b = T.apply_tf32(dict(T.CFG, compute_dt=BF, bf16=True, tf32=True))
    check("tf32=True on the bf16 arm is REFUSED out loud, not silently ignored",
          on_b is False and torch.backends.cuda.matmul.allow_tf32 is False)
    on_c = T.apply_tf32(dict(T.CFG, dtype="fp32", compute_dt=None, tf32=False))
    check("tf32=False leaves the flag off (byte-for-byte the old behaviour)",
          on_c is False and torch.backends.cuda.matmul.allow_tf32 is False)
    if DEV == "cuda":
        _wa = torch.randn(512, 512, device=DEV)
        _wb = torch.randn(512, 512, device=DEV)
        torch.backends.cuda.matmul.allow_tf32 = False
        _c32 = _wa @ _wb
        torch.backends.cuda.matmul.allow_tf32 = True
        _ctf = _wa @ _wb
        _tfrel = float((_ctf - _c32).abs().max()) / float(_c32.abs().max())
        check("TF32 is a rounding of the fp32 result, not a different magnitude",
              0 < _tfrel < 1e-2, f"relative diff {_tfrel:.2e} (10-bit mantissa vs bf16's 8)")
finally:
    torch.backends.cuda.matmul.allow_tf32 = _old_tf32

# ---- corpus preload vs memmap ----
_s_pre = T.Sampler([CBIN], 512, 4, 42, 65536, mode="epoch", holdout=0, eval_windows=0)
_old_cap, T.PRELOAD_MAX_BYTES = T.PRELOAD_MAX_BYTES, 0
try:
    _s_mmap = T.Sampler([CBIN], 512, 4, 42, 65536, mode="epoch", holdout=0, eval_windows=0)
finally:
    T.PRELOAD_MAX_BYTES = _old_cap
check("the preload cap really switches the two paths (ndarray vs np.memmap)",
      type(_s_pre.data[0]) is np.ndarray and type(_s_mmap.data[0]) is np.memmap,
      f"{type(_s_pre.data[0]).__name__} / {type(_s_mmap.data[0]).__name__}")
_same = all(torch.equal(_s_pre.get_batch(i, "cpu")[k], _s_mmap.get_batch(i, "cpu")[k])
            for i in range(3) for k in (0, 1))
check("preloaded batches are BIT-IDENTICAL to memmap batches (same tokens, no page-fault timing)",
      _same)
check("preload is capped (a 100 GB corpus is never slurped into RAM)",
      _old_cap <= 4 << 30 and "PRELOAD_MAX_BYTES" in tsrc and "over the" in tsrc)
check("no per-parameter isfinite sweep survives in the train step",
      "isfinite(p.grad" not in tsrc and "not torch.isfinite(total_norm)" in tsrc)
_clips = tsrc[tsrc.index("\n        clear_code_cache()"):tsrc.index("\n        lv = loss_sum / accum")]
check("exactly ONE clip per step (the pre-bucket second call is gone)",
      _clips.count("clip_grad_norm_(model.parameters()") == 1, f"{_clips.count('clip_grad_norm_')} call(s)")

# ---- train_log.csv: ONE handle, ONE header ----
print("\n== 13. train_log.csv: one handle, one header ==")
# RUNS §20: the first real V221 epoch shipped a train_log.csv with its header on line 1 AND line 1181,
# and the parser died on float("vram_gb"). Mechanism, with real handles: an append handle takes its
# position from the file AT OPEN, and rank 0 does not flush until step 20 -- so rank 1 opens a file
# that is still 0 bytes on disk, passes the same `tell()==0` "is this fresh?" gate, buffers a header,
# and pushes it when it closes. At EOF. Which is mid-file.
_p_two = os.path.join(TMP, "csv_two_openers.csv")
_h0, _h1 = open(_p_two, "a"), open(_p_two, "a")
_t0, _t1 = _h0.tell(), _h1.tell()
_h0.write("HDR\n")
_h1.write("HDR\n")
_h0.write("row\n")
_h0.flush()                                    # rank 0's first flush is 20 steps into the run
_h1.close()
_h0.close()
check("two openers BOTH pass the tell()==0 gate -- position is taken at open(), and rank 0 had not "
      "flushed yet, so the file was still 0 bytes", _t0 == 0 and _t1 == 0, f"{_t0} / {_t1}")
check("and the second handle's header therefore lands AFTER the rows -- the §20 defect, reproduced",
      open(_p_two).read() == "HDR\nrow\nHDR\n", repr(open(_p_two).read()))

# The gate is sound for the case it was written for: a resumed session opens a file that already has
# size, so tell() != 0 and no second header appears. Only a SECOND OPENER inside the same 0-byte
# window defeats it -- which is why the fix is one handle, not a different size test.
_p_rs = os.path.join(TMP, "csv_resume.csv")
with open(_p_rs, "w") as _fw:
    _fw.write("HDR\nrow\n")
_f = open(_p_rs, "a")
if _f.tell() == 0:
    _f.write("HDR\n")
_f.write("row2\n")
_f.close()
check("resume into an existing csv writes NO second header (tell()==0 is a sound fresh-file gate)",
      open(_p_rs).read() == "HDR\nrow\nrow2\n", repr(open(_p_rs).read()))

# What the trainer does now: only rank 0 holds a handle.
_p_one = os.path.join(TMP, "csv_rank0_only.csv")
_h = {}
for _r in (0, 1):
    _h[_r] = open(_p_one, "a") if _r == 0 else None
    if _h[_r] is not None and _h[_r].tell() == 0:
        _h[_r].write("HDR\n")
    if _r == 0:                                # every row write already lives under `if _rank0()`
        _h[_r].write("row\n")
        _h[_r].flush()
for _r in (1, 0):
    if _h[_r]:
        _h[_r].close()
check("gate the open on rank 0 and the file holds exactly ONE header, on line 1",
      open(_p_one).read() == "HDR\nrow\n", repr(open(_p_one).read()))

_tl = tsrc.split("\n")


def _guards_above(i):
    """Every if/for/while/with enclosing line i, innermost first."""
    out, limit = [], None
    for l in reversed(_tl[:i]):
        if not l.strip():
            continue
        ind = len(l) - len(l.lstrip())
        if limit is not None and ind >= limit:
            continue
        s = l.strip()
        if s.startswith(("if ", "for ", "while ", "with ")):
            out.append(s)
            limit = ind
        if ind == 0:
            break
    return out


_roww = [i for i, l in enumerate(_tl) if l.strip().startswith('log_f.write(f"{step}')]
check("the trainer opens train_log.csv ONLY on rank 0 (and no unguarded open survives)",
      'open(log_path, "a") if _rank0() else None' in tsrc
      and 'log_f = open(log_path, "a")\n' not in tsrc)
check("rank 1 dereferences nothing: the header write tests the handle and close() is guarded too",
      "if log_f is not None and log_f.tell() == 0:" in tsrc
      and "if log_f:\n        log_f.close()" in tsrc)
check("every CSV row write sits under a `_rank0()` guard -- rank 1 holds None, so an unguarded write "
      "would be an AttributeError at the first progress print",
      len(_roww) == 2 and all(any("_rank0()" in g for g in _guards_above(i)) for i in _roww),
      f"writes at line(s) {[i + 1 for i in _roww]}")

print(f"\n==== {len(PASS)} PASS / {len(FAIL)} FAIL ====")
for f in FAIL:
    print("  FAILED:", f)
sys.exit(1 if FAIL else 0)
