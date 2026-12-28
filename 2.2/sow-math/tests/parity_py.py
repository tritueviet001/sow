#!/usr/bin/env python3
# sow-math 2.2 parity check: C++ engine vs the 2.1 fp32-eager PyTorch reference.
#
# Loads the weights + one micro-batch that src/train.cu dumped (dump=1), runs the same
# forward/backward through 2.1's SowModel in fp32 eager (dt=None, use_fused=False), and
# diffs loss, the pre-head hidden state, and every parameter gradient norm.
#
#   ./build/sow_train dump=1 micro_bsz=1 ctx_len=512 accum=1 out_dir=out_parity ...
#   python3 tests/parity_py.py out_parity
import os, sys, types, re, struct
import numpy as np

REF  = os.environ.get("SOW_REF", "/home/wall/project/ai/sow-v2.0/2.1/sow-math")
EXTD = os.environ.get("SOW_TORCH_EXT", os.path.join(REF, "out_probe_fp32_12_True/torch_ext"))
os.environ["TORCH_EXTENSIONS_DIR"] = EXTD           # reuse the prebuilt sow_recurrence .so
sys.path.insert(0, REF)

dump = sys.argv[1] if len(sys.argv) > 1 else "out_parity"
DEF = (12, 768, 65536, 512, 2048)          # n_layer n_embd vocab ctx ce_chunk
LAYER, EMBD, VOCAB, CTX, CHUNK_CE = [int(v) if i < len(sys.argv) - 2 else d
                                     for i, (v, d) in enumerate(zip(sys.argv[2:], DEF))]

import torch
import torch.nn.functional as F
import sow_math_train_fp32 as T

# the fp32 recurrence extension (same source we ported into 2.2/src/wkv7.cu). Reusing 2.1's
# loader keeps the flags byte-identical to the cached build, so this is a cache hit, not a
# ~3-minute nvcc rebuild.
args = types.SimpleNamespace(
    n_layer=LAYER, n_embd=EMBD, vocab_size=VOCAB, head_size=64, dim_att=EMBD, ctx_len=CTX,
    bitnet=True, dt=None, use_fused=False, cache_codes=False, residual_fp32=False)
T.write_and_load_kernels(args, REF, False, False)

model = T.SowModel(args).cuda().float()
model.train()

# ---------------------------------------------------------------- load 2.2 checkpoint
ck = os.path.join(dump, "parity_ckpt.pt")
with open(ck, "rb") as f:
    magic = f.read(4); ver, step, toks = struct.unpack("<iqq", f.read(20))
    cfgi = struct.unpack("<8i", f.read(32)); cnt = struct.unpack("<i", f.read(4))[0]
    sd = {}
    for _ in range(cnt):
        nl = struct.unpack("<i", f.read(4))[0]; name = f.read(nl).decode()
        nd = struct.unpack("<i", f.read(4))[0]; shp = list(struct.unpack("<%dq" % nd, f.read(8*nd)))
        n = int(np.prod(shp)); data = np.frombuffer(f.read(4*n), dtype=np.float32).reshape(shp)
        sd[name] = torch.from_numpy(np.ascontiguousarray(data))
print(f"[ckpt] magic={magic} ver={ver} params={cnt}  cfg={cfgi}")

own = dict(model.named_parameters())
missing, unused = [], set(sd)
for k, p in own.items():
    src = sd.get(k)
    if src is None:
        missing.append(k); continue
    unused.discard(k)
    with torch.no_grad():
        p.copy_(src.reshape(p.shape).cuda())
if missing:
    print(f"[load] MISSING in dump ({len(missing)}): {missing[:12]}")
if unused:
    print(f"[load] extra in dump ({len(unused)}): {sorted(unused)[:12]}")

# ---------------------------------------------------------------- same micro-batch
hdr = open(os.path.join(dump, "parity_loss.txt")).read().split()
cpp_loss = float(hdr[0]); B, Tp, C = int(hdr[1]), int(hdr[2]), int(hdr[3])
x = torch.from_numpy(np.fromfile(os.path.join(dump, "parity_x.bin"), dtype=np.int64)).reshape(B, Tp).cuda()
y = torch.from_numpy(np.fromfile(os.path.join(dump, "parity_y.bin"), dtype=np.int64)).reshape(B, Tp).cuda()
torch.backends.cuda.matmul.allow_tf32 = False

hidden = model.forward_features(x, grad_cp=False).reshape(-1, C)
loss = T.chunked_ce_loss(hidden, model.head.weight, y.reshape(-1), CHUNK_CE, None)
loss.backward()

cpp_hidden = np.fromfile(os.path.join(dump, "parity_hidden.bin"), dtype=np.float32).reshape(B*Tp, C)
hn = hidden.detach().cpu().numpy()
print(f"\n[loss]   cpp {cpp_loss:.6f}   py {loss.item():.6f}   diff {abs(cpp_loss-loss.item()):.3e}")
print(f"[hidden] max|d| {np.abs(hn-cpp_hidden).max():.3e}   rel {np.abs(hn-cpp_hidden).max()/max(np.abs(cpp_hidden).max(),1e-30):.3e}"
      f"   |h|cpp {np.abs(cpp_hidden).max():.3e}")

cpp_g = {}
for line in open(os.path.join(dump, "parity_grads.txt")):
    nm, v = line.split(); cpp_g[nm] = float(v)

rows = []
for k, p in own.items():
    g = p.grad
    pn = 0.0 if g is None else float(g.norm().item())
    cn = cpp_g.get(k)
    rel = abs(pn-cn)/max(abs(pn), abs(cn), 1e-30) if cn is not None else float("nan")
    rows.append((k, cn, pn, rel))
bad = [r for r in rows if r[3] == r[3] and r[3] > 0.02]
rows.sort(key=lambda r: -(r[2] if r[2] == r[2] else 0))
print(f"\n[grads] {len(rows)} params, {len(bad)} with relative diff > 2%")
print(f"{'param':30s} {'cpp':>12s} {'python':>12s} {'rel':>10s}")
for r in rows[:15]:
    print(f"{r[0]:30s} {r[1]:12.4e} {r[2]:12.4e} {r[3]:10.3e}")
if bad:
    print("\n-- mismatches > 2% --")
    for r in sorted(bad, key=lambda r: -r[3])[:25]:
        print(f"{r[0]:30s} {r[1]:12.4e} {r[2]:12.4e} {r[3]:10.3e}")
tot_cpp = float(np.sqrt(sum(v*v for v in cpp_g.values())))
tot_py  = float(np.sqrt(sum((p.grad.norm().item()**2) if p.grad is not None else 0.0 for p in own.values())))
print(f"\n[gnorm] cpp {tot_cpp:.4e}  py {tot_py:.4e}  rel {abs(tot_cpp-tot_py)/max(tot_cpp,tot_py):.3e}")
print("RESULT:", "PASS" if (len(bad) == 0 and abs(cpp_loss-loss.item()) < 0.02) else "FAIL")
