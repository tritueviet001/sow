#!/usr/bin/env python3
# Why does blocks.*.ffn.value.weight's dW differ from the C++ engine by a constant ~4.5%?
# Capture the real input `k` and grad `dy` of layer 0's ffn.value and try candidate formulas.
import os, sys, types
os.environ["TORCH_EXTENSIONS_DIR"] = os.environ.get(
    "SOW_TORCH_EXT", "/home/wall/project/ai/sow-v2.0/2.1/sow-math/out_probe_fp32_12_True/torch_ext")
sys.path.insert(0, "/home/wall/project/ai/sow-v2.0/2.1/sow-math")
REF = "/home/wall/project/ai/sow-v2.0/2.1/sow-math"
import numpy as np, torch, struct
import sow_math_train_fp32 as T
args = types.SimpleNamespace(n_layer=12, n_embd=768, vocab_size=65536, head_size=64, dim_att=768,
                             ctx_len=512, bitnet=True, dt=None, use_fused=False,
                             cache_codes=False, residual_fp32=False)
T.write_and_load_kernels(args, REF, False, False)

dump = sys.argv[1] if len(sys.argv) > 1 else "out_parity"
with open(os.path.join(dump, "parity_ckpt.pt"), "rb") as f:
    f.read(4); ver, step, toks = struct.unpack("<iqq", f.read(20))
    cfgi = struct.unpack("<8i", f.read(32)); cnt = struct.unpack("<i", f.read(4))[0]
    sd = {}
    for _ in range(cnt):
        nl = struct.unpack("<i", f.read(4))[0]; name = f.read(nl).decode()
        nd = struct.unpack("<i", f.read(4))[0]; shp = list(struct.unpack("<%dq" % nd, f.read(8*nd)))
        n = int(np.prod(shp))
        sd[name] = torch.from_numpy(np.frombuffer(f.read(4*n), dtype=np.float32).reshape(shp).copy())
model = T.SowModel(args).cuda().float(); model.train()
with torch.no_grad():
    for k, p in model.named_parameters(): p.copy_(sd[k].reshape(p.shape).cuda())

cap = {}
import torch.nn.functional as F
_cm = model.blocks[0].ffn
def cm_fwd(x):
    xx = F.pad(x, (0, 0, 1, -1)) - x
    k = x + xx * _cm.x_k
    k = torch.relu(T.backbone_linear(k, _cm.key.weight, True, None, False)) ** 2
    out = T.backbone_linear(k, _cm.value.weight, True, None, False)
    cap["k"] = k.detach()
    out.register_hook(lambda g: cap.__setitem__("dy", g.detach()))
    return out
_cm.forward = cm_fwd

x = torch.from_numpy(np.fromfile(os.path.join(dump, "parity_x.bin"), dtype=np.int64)).reshape(1, 512).cuda()
y = torch.from_numpy(np.fromfile(os.path.join(dump, "parity_y.bin"), dtype=np.int64)).reshape(1, 512).cuda()
torch.backends.cuda.matmul.allow_tf32 = False
h = model.forward_features(x, grad_cp=False).reshape(-1, 768)
T.chunked_ce_loss(h, model.head.weight, y.reshape(-1), 2048, None).backward()
print("after bwd, cap keys:", list(cap.keys()))

k = cap["k"].reshape(-1, 3072); dy = cap["dy"].reshape(-1, 768)
q = T.activation_quant(k)
print("k    shape", tuple(k.shape), "max", k.max().item(), "rowmin-of-absmax", k.abs().amax(1).min().item())
print("||k||", k.norm().item(), "||q||", q.norm().item(), " ratio", (q.norm()/k.norm()).item())
for lbl, X in [("dy^T@q(k)", q), ("dy^T@k", k),
               ("dy^T@q_globalabsmax", (lambda t: (t.round_().clamp_(-128,127)))(
                    k * (127.0/k.abs().max().clamp(min=1e-5))).div_(127.0/k.abs().max().clamp(min=1e-5))),
               ("dy^T@sqrt(k)??", torch.sqrt(k))]:
    dw = dy.t() @ X
    print(f"  {lbl:24s} ||dw|| = {dw.norm().item():.6e}")
print("python actual  ", v0.weight.grad.norm().item())
print("cpp dumped      5.4654e+00")
