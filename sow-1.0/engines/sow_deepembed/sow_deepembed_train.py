# ==== CFG (rewritten by scripts/push_kernel.py — keep one assignment per line) ====
CFG = dict(
    smoke=True,              # True: short throughput/loss check, False: full run
    smoke_steps=200,
    data_file="",            # "" = auto-discover (/kaggle/input/*/*.bin, ./data_pkg*/*.bin or ./*.bin)
    bitnet=True,             # True: ternary BitLinear backbone; False: plain fp32 nn.Linear
    deep_emb_dim=16,         # d of the per-token d x d DeepEmbed matrix; 0 disables it (= plain sow-ternary).
                             # d=16 -> 201M extra fp32 params (0.80GB weights + 0.80 grad + 1.61 AdamW = 3.2GB).
                             # rwkv_v7a uses d=32, which is 4x that = 12.9GB and cannot fit a 16GB P100.
    ctx_len=512,             # must be divisible by 16
    micro_bsz=12,            # 6144 tok/step = exactly sow-ternary run 2, so this run differs by ONE variable
    n_layer=12,
    n_embd=768,
    vocab_size=65536,
    head_size=64,
    lr_init=6e-4,
    lr_final=6e-5,
    warmup_steps=267,        # 267 x 6144 tok = the same 1.64M-token warmup the smoke validated
    beta1=0.9,
    beta2=0.99,
    adam_eps=1e-18,
    weight_decay=0.1,
    grad_clip=1.0,
    exit_tokens=0,           # 0 = no cosine decay (constant lr after warmup); set after measuring tok/s
    time_budget_min=25,      # self-exit before Kaggle kills the session (full run: ~500)
    ckpt_every_min=30,
    ce_chunk=2048,
    seed=42,
    out_dir="",              # "" = /kaggle/working if present else ./out
    resume="",               # "" = auto-scan /kaggle/input/*/ckpt_latest.pt; "none" disables
    grad_cp=True,            # DeepEmbed adds ~3.2GB of optimizer state, so the grad_cp=False config
                             # sow-ternary used (15.35GB at micro_bsz=12) no longer fits 16GB. Costs ~19%.
    bench_bsz="",            # e.g. "16,32,48": measure kt/s + peak VRAM per micro_bsz, then exit
    bench_grad_cp="1",       # "1,0": also sweep grad_cp on/off (crossed with bench_bsz)
    bench_steps=30,          # timed steps per bench point (after 5 warmup steps)
)
# ==== END CFG ====

import os, sys, math, time, glob, json, signal, argparse, hashlib, subprocess
import numpy as np
import torch


def ensure_compatible_torch():
    """Kaggle's preinstalled torch (2.10+cu128) dropped sm_60 (P100). Reinstall a
    Pascal-capable build and re-exec ourselves. Costs ~3-5 min once per session."""
    if not torch.cuda.is_available():
        return
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    if arch in torch.cuda.get_arch_list():
        return
    if os.environ.get("SOW_TORCH_REINSTALLED"):
        sys.exit(f"[env] torch {torch.__version__} still lacks {arch} after reinstall — giving up")
    print(f"[env] torch {torch.__version__} arch list {torch.cuda.get_arch_list()} lacks {arch}")
    print("[env] installing torch==2.7.1+cu126 (supports sm_50..sm_90) ...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q",
                           "torch==2.7.1", "--index-url", "https://download.pytorch.org/whl/cu126"])
    os.environ["SOW_TORCH_REINSTALLED"] = "1"
    print("[env] restarting with new torch ...", flush=True)
    os.execv(sys.executable, [sys.executable] + sys.argv)


if __name__ == "__main__":
    # Guarded so sow_deepembed_infer.py / _export.py can import the quantizer and the model from
    # here (one source of truth — no second copy to keep in sync). Importing must never trigger a
    # torch reinstall + os.execv; on Kaggle this file IS __main__, so the runner behaviour is
    # unchanged.
    ensure_compatible_torch()

import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.checkpoint import checkpoint as ckpt_fn
from torch.utils.cpp_extension import load


def weight_quant(w):
    """Fake-quantize weights to ternary * per-tensor scale. s=1/mean(|W|)."""
    dt = w.dtype
    wf = w.detach().float()
    s = 1.0 / wf.abs().mean().clamp_(min=1e-5)
    return ((wf * s).round().clamp_(-1, 1) / s).to(dt)


def activation_quant(x):
    """Fake-quantize activations to int8 with per-token (last-dim) absmax scaling."""
    dt = x.dtype
    xf = x.detach().float()
    s = 127.0 / xf.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    return ((xf * s).round().clamp_(-128, 127) / s).to(dt)


class BitLinear(nn.Linear):
    """nn.Linear with b1.58 ternary weights + int8 activations, STE in the forward."""
    def forward(self, x):
        w = self.weight
        x_q = x + (activation_quant(x) - x).detach()
        w_q = w + (weight_quant(w) - w).detach()
        return F.linear(x_q, w_q, self.bias).contiguous()


def get_ternary_codes(w):
    s = 1.0 / w.detach().abs().mean().clamp_(min=1e-5)
    return (w.detach().float() * s).round().clamp_(-1, 1).to(torch.int8)


def ternary_stats(w):
    codes = get_ternary_codes(w)
    n = codes.numel()
    return {"neg": (codes == -1).sum().item() / n,
            "zero": (codes == 0).sum().item() / n,
            "pos": (codes == 1).sum().item() / n}


def make_linear(args, in_features, out_features):
    """BitLinear when --bitnet, else a plain fp32 nn.Linear. All backbone matmuls
    go through here; emb + head stay full precision (standard BitNet-LLM recipe)."""
    cls = BitLinear if getattr(args, "bitnet", False) else nn.Linear
    return cls(in_features, out_features, bias=False)


CUDA_CU_SRC = r"""
#include <cuda_bf16.h>
#include <assert.h>

using bf = float;
__device__ inline float to_float(const bf & u) { return u; }
__device__ inline bf to_bf(const float & u) { return u; }

typedef bf * __restrict__ F_;

__global__ void forward_kernel(int T, int H, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, bf* y_, float* s_, float* sa_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;

    float state[C] = {0};
    __shared__ float q[C], k[C], w[C], a[C], b[C];

    for (int t = 0; t < T; t++) {
        int ind = bb*T*H*C + t*H*C + hh * C + i;
        __syncthreads();
        q[i] = to_float(q_[ind]);
        w[i] = __expf(-__expf(to_float(w_[ind])));
        k[i] = to_float(k_[ind]);
        a[i] = to_float(a_[ind]);
        b[i] = to_float(b_[ind]);
        __syncthreads();

        float sa = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            sa += a[j] * state[j];
        }
        sa_[ind] = sa;

        float v = to_float(v_[ind]);
        float y = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            float& s = state[j];
            s = s * w[j] + sa * b[j] + k[j] * v;
            y += s * q[j];
        }
        y_[ind] = to_bf(y);

        if ((t+1)%_CHUNK_LEN_ == 0) {
            int base = (bb*H+hh)*(T/_CHUNK_LEN_)*C*C + (t/_CHUNK_LEN_)*C*C + i;
#pragma unroll
            for (int j = 0; j < C; j++) {
                s_[base + j*C] = state[j];
            }
        }
    }
}

__global__ void backward_kernel(int T, int H, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, F_ dy_, float * __restrict__ s_, float * __restrict__ sa_, bf* dw_, bf* dq_, bf* dk_, bf* dv_, bf* da_, bf* db_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;

    float stateT[C] = {0}, dstate[C] = {0}, dstateT[C] = {0};
    __shared__ float w[C], q[C], k[C], v[C], a[C], b[C], dy[C], sa[C], dSb_shared[C];
    float qi, wi, ki, ai, bi, dyi;

    for (int t = T-1; t >= 0; t--) {
        int ind = bb*T*H*C + t*H*C + hh * C + i;
        __syncthreads();
        q[i] = qi = to_float(q_[ind]);
        float wi_fac = -__expf(to_float(w_[ind]));
        w[i] = wi = __expf(wi_fac);
        k[i] = ki = to_float(k_[ind]);
        a[i] = ai = to_float(a_[ind]);
        b[i] = bi = to_float(b_[ind]);
        v[i] = to_float(v_[ind]);
        dy[i] = dyi = to_float(dy_[ind]);
        sa[i] = sa_[ind];
        __syncthreads();

        if ((t+1)%_CHUNK_LEN_ == 0) {
            int base = (bb*H+hh)*(T/_CHUNK_LEN_)*C*C + (t/_CHUNK_LEN_)*C*C + i*C;
#pragma unroll
            for (int j = 0; j < C; j++) {
                stateT[j] = s_[base + j];
            }
        }

        float dq = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            dq += stateT[j]*dy[j];
        }
        dq_[ind] = to_bf(dq);

        float iwi = 1.0f/wi;
#pragma unroll
        for (int j = 0; j < C; j++) {
            stateT[j] = (stateT[j] - ki*v[j] - bi*sa[j]) * iwi;
            dstate[j] += dyi * q[j];
            dstateT[j] += qi * dy[j];
        }

        float dw = 0, dk = 0, dv = 0, db = 0, dSb = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            dw += dstateT[j]*stateT[j];
            dk += dstateT[j]*v[j];
            dv += dstate[j]*k[j];
            dSb += dstate[j]*b[j];
            db += dstateT[j]*sa[j];
        }
        dw_[ind] = to_bf(dw * wi * wi_fac);
        dk_[ind] = to_bf(dk);
        dv_[ind] = to_bf(dv);
        db_[ind] = to_bf(db);

        __syncthreads();
        dSb_shared[i] = dSb;
        __syncthreads();

        float da = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            da += stateT[j]*dSb_shared[j];
        }
        da_[ind] = to_bf(da);

#pragma unroll
        for (int j = 0; j < C; j++) {
            dstate[j] = dstate[j]*w[j] + dSb * a[j];
            dstateT[j] = dstateT[j]*wi + ai * dSb_shared[j];
        }
    }
}

void cuda_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa) {
    forward_kernel<<<dim3(H,B), dim3(_C_)>>>(T,H,w,q,k,v,z,a,y,s,sa);
}
void cuda_backward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da) {
    assert(T%_CHUNK_LEN_ == 0);
    backward_kernel<<<dim3(H,B), dim3(_C_)>>>(T,H,w,q,k,v,z,a,dy,s,sa,dw,dq,dk,dv,dz,da);
}
"""

CUDA_CPP_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
using bf = float;

void cuda_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa);

void forward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_forward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)y.data_ptr(), (float*)s.data_ptr(), (float*)sa.data_ptr());
}

void cuda_backward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da);

void backward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &dy,
        torch::Tensor &s, torch::Tensor &sa, torch::Tensor &dw, torch::Tensor &dq, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &dz, torch::Tensor &da) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_backward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)dy.data_ptr(),
            (float*)s.data_ptr(), (float*)sa.data_ptr(), (bf*)dw.data_ptr(), (bf*)dq.data_ptr(), (bf*)dk.data_ptr(), (bf*)dv.data_ptr(), (bf*)dz.data_ptr(), (bf*)da.data_ptr());
}

TORCH_LIBRARY(sow_recurrence, m) {
    m.def("forward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor(a!) y, Tensor(b!) s, Tensor(c!) sa) -> ()");
    m.def("backward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor dy, Tensor s, Tensor sa, Tensor(a!) dw, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, Tensor(e!) dz, Tensor(f!) da) -> ()");
}

TORCH_LIBRARY_IMPL(sow_recurrence, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
"""

CHUNK_LEN = 16

def write_and_load_kernel(head_size, work_dir):
    cuda_dir = os.path.join(work_dir, "cuda_src")
    os.makedirs(cuda_dir, exist_ok=True)
    cu_path = os.path.join(cuda_dir, "sow_recurrence_cuda.cu")
    cpp_path = os.path.join(cuda_dir, "sow_recurrence_op.cpp")
    # prefer on-disk copies next to this script (local dev); fall back to embedded strings
    here = os.path.dirname(os.path.abspath(__file__))
    disk_cu = os.path.join(here, "cuda", "sow_recurrence_cuda.cu")
    disk_cpp = os.path.join(here, "cuda", "sow_recurrence_op.cpp")
    cu_src, cpp_src = CUDA_CU_SRC, CUDA_CPP_SRC
    if os.path.exists(disk_cu) and os.path.exists(disk_cpp):
        cu_src = open(disk_cu).read()
        cpp_src = open(disk_cpp).read()
        h1 = hashlib.md5(cu_src.strip().encode()).hexdigest()[:8]
        h2 = hashlib.md5(CUDA_CU_SRC.strip().encode()).hexdigest()[:8]
        print(f"[kernel] using on-disk cuda sources (disk {h1} vs embedded {h2})")
    else:
        print("[kernel] using embedded cuda sources")
    open(cu_path, "w").write(cu_src)
    open(cpp_path, "w").write(cpp_src)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(work_dir, "torch_ext"))
    flags = ["-res-usage", f"-D_C_={head_size}", f"-D_CHUNK_LEN_={CHUNK_LEN}",
             "--use_fast_math", "-O3", "-Xptxas -O3", "--extra-device-vectorization"]
    t0 = time.time()
    load(name="sow_recurrence", sources=[cu_path, cpp_path], is_python_module=False,
         verbose=True, extra_cuda_cflags=flags)
    print(f"[kernel] compiled in {time.time()-t0:.0f}s")

class SowRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, q, k, v, z, b):
        B, T, H, C = w.shape
        assert T % CHUNK_LEN == 0
        assert all(i.dtype == torch.float32 for i in [w, q, k, v, z, b])
        assert all(i.is_contiguous() for i in [w, q, k, v, z, b])
        y = torch.empty_like(v)
        s = torch.empty(B, H, T // CHUNK_LEN, C, C, dtype=torch.float32, device=w.device)
        sa = torch.empty(B, T, H, C, dtype=torch.float32, device=w.device)
        torch.ops.sow_recurrence.forward(w, q, k, v, z, b, y, s, sa)
        ctx.save_for_backward(w, q, k, v, z, b, s, sa)
        return y

    @staticmethod
    def backward(ctx, dy):
        dy = dy.contiguous()
        assert dy.dtype == torch.float32
        w, q, k, v, z, b, s, sa = ctx.saved_tensors
        dw, dq, dk, dv, dz, db = [torch.empty_like(x) for x in [w, q, k, v, z, b]]
        torch.ops.sow_recurrence.backward(w, q, k, v, z, b, dy, s, sa, dw, dq, dk, dv, dz, db)
        return dw, dq, dk, dv, dz, db

def run_sow_recurrence(q, w, k, v, a, b, head_size):
    B, T, HC = q.shape
    q, w, k, v, a, b = [i.view(B, T, HC // head_size, head_size) for i in [q, w, k, v, a, b]]
    return SowRecurrence.apply(w, q, k, v, a, b).view(B, T, HC)


class SowTimeMix(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.head_size = args.head_size
        self.n_head = args.dim_att // self.head_size
        assert args.dim_att % self.n_head == 0
        H, N, C = self.n_head, self.head_size, args.n_embd
        with torch.no_grad():
            ratio_0_to_1 = layer_id / (args.n_layer - 1)
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)
            ddd = torch.ones(1, 1, C)
            for i in range(C):
                ddd[0, 0, i] = i / C
            self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

            def ortho_init(x, scale):
                shape = x.shape
                gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1
                nn.init.orthogonal_(x, gain=gain * scale)
                return x

            www = torch.zeros(C)
            zigzag = torch.zeros(C)
            linear = torch.zeros(C)
            for n in range(C):
                linear[n] = n / (C - 1) - 0.5
                zigzag[n] = ((n % N) - ((N - 1) / 2)) / ((N - 1) / 2)
                zigzag[n] = zigzag[n] * abs(zigzag[n])
                www[n] = -6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3)

            D_DECAY_LORA = max(32, int(round((2.5 * (C ** 0.5)) / 32) * 32))
            self.w1 = nn.Parameter(torch.zeros(C, D_DECAY_LORA))
            self.w2 = nn.Parameter(ortho_init(torch.zeros(D_DECAY_LORA, C), 0.1))
            self.w0 = nn.Parameter(www.reshape(1, 1, C) + 0.5 + zigzag * 2.5)

            D_AAA_LORA = max(32, int(round((2.5 * (C ** 0.5)) / 32) * 32))
            self.a1 = nn.Parameter(torch.zeros(C, D_AAA_LORA))
            self.a2 = nn.Parameter(ortho_init(torch.zeros(D_AAA_LORA, C), 0.1))
            self.a0 = nn.Parameter(torch.zeros(1, 1, C) - 0.19 + zigzag * 0.3 + linear * 0.4)

            D_MV_LORA = max(32, int(round((1.7 * (C ** 0.5)) / 32) * 32))
            self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
            self.v2 = nn.Parameter(ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
            self.v0 = nn.Parameter(torch.zeros(1, 1, C) + 0.73 - linear * 0.4)

            D_GATE_LORA = max(32, int(round((5 * (C ** 0.5)) / 32) * 32))
            self.g1 = nn.Parameter(torch.zeros(C, D_GATE_LORA))
            self.g2 = nn.Parameter(ortho_init(torch.zeros(D_GATE_LORA, C), 0.1))

            self.k_k = nn.Parameter(torch.zeros(1, 1, C) + 0.71 - linear * 0.1)
            self.k_a = nn.Parameter(torch.zeros(1, 1, C) + 1.02)
            self.r_k = nn.Parameter(torch.zeros(H, N) - 0.04)

            self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
            # Backbone projections: ternary BitLinear under --bitnet (see make_linear).
            self.receptance = make_linear(args, C, C)
            self.key = make_linear(args, C, C)
            self.value = make_linear(args, C, C)
            self.output = make_linear(args, C, C)
            self.ln_x = nn.GroupNorm(H, C, eps=64e-5)

            self.receptance.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.key.weight.data.uniform_(-0.05 / (C ** 0.5), 0.05 / (C ** 0.5))
            self.value.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.output.weight.data.zero_()

    def forward(self, x, v_first):
        B, T, C = x.size()
        H = self.n_head
        xx = self.time_shift(x) - x

        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = -F.softplus(-(self.w0 + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5  # soft-clamp to (-inf, -0.5)
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)

        x = run_sow_recurrence(r, w, k, v, -kk, kk * a, self.head_size)
        x = self.ln_x(x.view(B * T, C)).view(B, T, C)

        x = x + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * self.r_k).sum(dim=-1, keepdim=True) * v.view(B, T, H, -1)).view(B, T, C)
        x = self.output(x * g)
        return x, v_first


DEEP_EMB_STATS = {"on": False}   # main() flips this on for the one step it wants gain stats from


class SowChannelMix(nn.Module):
    """ffn of rwkv_v7a_demo.py: squared-relu channel mix, plus (when deep_emb_dim > 0) a
    per-token DeepEmbed gain on the hidden state.

    s_emb is an nn.Embedding[vocab, d*d] read one row per token — the whole point is that it
    is a LOOKUP, not a matmul, so it costs memory and (almost) no FLOPs. s_emb_x is the shared
    pathway rwkv_v7a folds into s_emb at load time (`s_emb.weight += emb.weight @ s_emb_x.T`):
    it lets a rarely-seen token still get a sensible matrix out of its embedding.

    Init: s1=0 and s2=orthogonal(0.1) => ss=0 => gain = s0 = 1 exactly, so the module is a
    no-op at step 0 and cannot destabilise the ternary backbone before it has learnt anything.
    s_emb must NOT also start at ~0: ss = (x@s1) @ s_emb is a product of two factors, and with
    both zero neither would ever receive gradient (grad_s1 ~ s_emb, grad_s_emb ~ x@s1)."""
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.deep_emb_dim = getattr(args, "deep_emb_dim", 0)
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)
            ddd = torch.ones(1, 1, args.n_embd)
            for i in range(args.n_embd):
                ddd[0, 0, i] = i / args.n_embd
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4))

        self.key = make_linear(args, args.n_embd, args.n_embd * 4)
        self.value = make_linear(args, args.n_embd * 4, args.n_embd)

        self.key.weight.data.uniform_(-0.5 / (args.n_embd ** 0.5), 0.5 / (args.n_embd ** 0.5))
        self.value.weight.data.zero_()

        if self.deep_emb_dim > 0:
            d, C = self.deep_emb_dim, args.n_embd
            self.s1 = nn.Parameter(torch.zeros(C, d))
            self.s2 = nn.Parameter(torch.zeros(d, C * 4))
            self.s0 = nn.Parameter(torch.ones(C * 4))
            self.s_emb = nn.Embedding(args.vocab_size, d * d)       # full precision (it is an embedding)
            self.s_emb_x = nn.Linear(C, d * d, bias=False)          # full precision
            self.gain_stat = None                                   # filled in forward, read by the report

    def forward(self, x, idx, x_emb):
        xx = F.pad(x, (0, 0, 1, -1)) - x
        k = x + xx * self.x_k
        k = torch.relu(self.key(k)) ** 2
        if self.deep_emb_dim > 0:
            B, T, _ = x.shape
            d = self.deep_emb_dim
            semb = (self.s_emb(idx) + self.s_emb_x(x_emb)).view(B, T, d, d)
            ss = ((x @ self.s1).view(B, T, 1, d) @ semb).view(B, T, d)
            gain = (ss @ self.s2) + self.s0
            k = k * gain
            if DEEP_EMB_STATS["on"]:   # off in the hot path: 4 reductions over [B,T,4C] per layer
                g = gain.detach()
                self.gain_stat = torch.stack([g.mean(), g.abs().mean(), g.amin(), g.amax()])
        return self.value(k)


class Block(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(args.n_embd)
        self.ln2 = nn.LayerNorm(args.n_embd)
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(args.n_embd)   # applied by SowModel, see forward_features
        self.att = SowTimeMix(args, layer_id)
        self.ffn = SowChannelMix(args, layer_id)

    def forward(self, x, idx, x_emb, v_first):
        x_attn, v_first = self.att(self.ln1(x), v_first)
        x = x + x_attn
        x = x + self.ffn(self.ln2(x), idx, x_emb)
        return x, v_first


class SowModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.emb = nn.Embedding(args.vocab_size, args.n_embd)     # full precision
        self.blocks = nn.ModuleList([Block(args, i) for i in range(args.n_layer)])
        self.ln_out = nn.LayerNorm(args.n_embd)
        self.head = nn.Linear(args.n_embd, args.vocab_size, bias=False)  # full precision

    def forward_features(self, idx, grad_cp=True):
        # ln0 is hoisted out of block 0 (it keeps the blocks.0.ln0 parameter name) because every
        # DeepEmbed layer needs the same normalised embedding that rwkv_v7a folds into s_emb.
        x = self.blocks[0].ln0(self.emb(idx))
        x_emb = x
        v_first = torch.empty_like(x)
        for block in self.blocks:
            if grad_cp and self.training:
                x, v_first = ckpt_fn(block, x, idx, x_emb, v_first, use_reentrant=False)
            else:
                x, v_first = block(x, idx, x_emb, v_first)
        return self.ln_out(x)


@torch.no_grad()
def apply_init_weight(model, args):
    """Reference weight initialisation for the sow backbone.
    Module __init__ already sets x_*, w0/w1/w2, a*, v*, g*, k_k, k_a, r_k, LNs,
    att.output=0, ffn.value=0 — here we set the remaining official rules.
    Orthogonal init runs on the fp32 master weights of BitLinear too; the forward
    fake-quantizes them to ternary each step."""
    nn.init.uniform_(model.emb.weight, a=-1e-4, b=1e-4)
    if args.vocab_size > args.n_embd:
        gain = 0.5 * math.sqrt(args.vocab_size / args.n_embd)
    else:
        gain = 0.5
    nn.init.orthogonal_(model.head.weight, gain=gain)
    for i, block in enumerate(model.blocks):
        nn.init.orthogonal_(block.att.key.weight, gain=0.1)
        nn.init.orthogonal_(block.att.receptance.weight, gain=1.0)
        nn.init.orthogonal_(block.att.value.weight, gain=1.0)
        nn.init.orthogonal_(block.ffn.key.weight, gain=1.0)
        block.att.output.weight.zero_()
        block.ffn.value.weight.zero_()
        layer_scale = (1 + i) / args.n_layer
        block.att.ln_x.weight.fill_(layer_scale ** 0.7)
        if getattr(args, "deep_emb_dim", 0) > 0:
            d = args.deep_emb_dim
            # s1=0, s2=ortho(0.1), s0=1  =>  gain == 1 at step 0 (ffn identical to sow-ternary).
            block.ffn.s1.zero_()
            nn.init.orthogonal_(block.ffn.s2, gain=0.1)
            block.ffn.s0.fill_(1.0)
            # s_emb rows are d x d matrices acting on (x @ s1); unit-ish singular values.
            # NOT near-zero — see the SowChannelMix docstring for why that would deadlock.
            nn.init.normal_(block.ffn.s_emb.weight, mean=0.0, std=d ** -0.5)
            block.ffn.s_emb_x.weight.zero_()


def chunked_ce_loss(hidden, head_weight, targets, ce_chunk):
    BT = hidden.shape[0]
    total = hidden.new_zeros(())
    def chunk_loss(h, y):
        logits = F.linear(h, head_weight)
        ce = F.cross_entropy(logits.float(), y, reduction="sum")
        l2 = 0.5e-4 * (logits.max(dim=-1).values ** 2).sum()
        return ce + l2
    for s in range(0, BT, ce_chunk):
        e = min(s + ce_chunk, BT)
        total = total + ckpt_fn(chunk_loss, hidden[s:e], targets[s:e], use_reentrant=False)
    return total / BT


def build_optimizer(model, cfg):
    lr_decay, lr_1x, lr_2x = [], [], []
    for n, p in model.named_parameters():
        if "att.w0" in n:
            lr_2x.append(p)
        elif (len(p.squeeze().shape) >= 2) and (cfg["weight_decay"] > 0) and (".weight" in n):
            lr_decay.append(p)
        else:
            lr_1x.append(p)
    groups = [
        {"params": lr_1x, "weight_decay": 0.0, "my_lr_scale": 1.0},
        {"params": lr_2x, "weight_decay": 0.0, "my_lr_scale": 2.0},
        {"params": lr_decay, "weight_decay": cfg["weight_decay"], "my_lr_scale": 1.0},
    ]
    print(f"[opt] params 1x={sum(p.numel() for p in lr_1x):,} 2x={sum(p.numel() for p in lr_2x):,} decay={sum(p.numel() for p in lr_decay):,}")
    # fp32 AdamW ONLY. BitNet's near-zero master weights give tiny grads; 8-bit
    # AdamW would round the squared-grad to 0 and (with eps=1e-18) detonate the loss.
    return torch.optim.AdamW(groups, lr=cfg["lr_init"], betas=(cfg["beta1"], cfg["beta2"]),
                             eps=cfg["adam_eps"], weight_decay=0.0, amsgrad=False)


def lr_at(step, tokens_seen, cfg, tokens_per_step):
    lr = cfg["lr_init"]
    if cfg["exit_tokens"] > 0:
        warmup_tokens = cfg["warmup_steps"] * tokens_per_step
        progress = (tokens_seen - warmup_tokens) / max(1, cfg["exit_tokens"] - warmup_tokens)
        progress = max(0.0, min(1.0, progress))
        f = cfg["lr_final"] / cfg["lr_init"]
        lr_mult = (0.5 + f / 2) + (0.5 - f / 2) * math.cos(math.pi * progress)
        lr = cfg["lr_init"] * lr_mult
    if step < cfg["warmup_steps"]:
        lr = lr * (0.01 + 0.99 * step / cfg["warmup_steps"])
    return lr


class Sampler:
    def __init__(self, data_file, ctx_len, micro_bsz, seed, vocab_size):
        self.synthetic = data_file is None
        if self.synthetic:
            print("[data] NO data file found -> synthetic repeating pattern (throughput/sanity only)")
            rng = np.random.default_rng(seed)
            pattern = rng.integers(1, min(vocab_size, 60000), size=4099, dtype=np.uint16)  # prime-ish length
            self.data = np.tile(pattern, 3000)  # ~12M tokens, highly learnable
        else:
            self.data = np.memmap(data_file, dtype=np.uint16, mode="r")
            print(f"[data] {data_file}: {len(self.data):,} tokens")
        self.n = len(self.data)
        self.ctx_len = ctx_len
        self.micro_bsz = micro_bsz
        self.seed = seed
        assert self.n > ctx_len + 2, "data too small"

    def get_batch(self, step, device):
        rng = np.random.default_rng([self.seed, step])
        offs = rng.integers(0, self.n - self.ctx_len - 1, size=self.micro_bsz)
        buf = np.stack([np.asarray(self.data[o:o + self.ctx_len + 1], dtype=np.int64) for o in offs])
        t = torch.from_numpy(buf)
        x = t[:, :-1].to(device, non_blocking=True)
        y = t[:, 1:].to(device, non_blocking=True)
        return x, y


def find_data_file(cfg):
    if os.path.isdir("/kaggle/input"):
        print(f"[data] /kaggle/input tree: {glob.glob('/kaggle/input/**/*', recursive=True)[:30]}")
    if cfg["data_file"] and cfg["data_file"] != "none":
        return cfg["data_file"]
    cands = []
    here = os.path.dirname(os.path.abspath(__file__))
    for pat in ["/kaggle/input/**/*.bin", os.path.join(here, "*.bin"),
                os.path.join(here, "data_pkg*", "*.bin"), "./*.bin"]:
        cands += glob.glob(pat, recursive=True)
    cands = [c for c in cands if os.path.getsize(c) > 1_000_000]
    if cands:
        cands.sort(key=os.path.getsize, reverse=True)
        return cands[0]
    return None


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

def save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=True):
    path = os.path.join(out_dir, "ckpt_latest.pt")
    if keep_prev and os.path.exists(path):
        os.replace(path, os.path.join(out_dir, "ckpt_prev.pt"))
    atomic_save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "cfg": {k: v for k, v in cfg.items()},
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }, path)
    print(f"[ckpt] saved step={step} tokens={tokens_seen:,} -> {path}")

def find_resume_ckpt(cfg, out_dir):
    if cfg["resume"] == "none":
        return None
    if cfg["resume"]:
        return cfg["resume"]
    cands = glob.glob("/kaggle/input/**/ckpt_latest.pt", recursive=True) + [os.path.join(out_dir, "ckpt_latest.pt")]
    cands = [c for c in cands if os.path.exists(c)]
    return cands[0] if cands else None


def run_bench(cfg, model, opt, sampler):
    sizes = [int(s) for s in str(cfg["bench_bsz"]).split(",") if s.strip()]
    gcs = [s.strip() in ("1", "True", "true") for s in str(cfg["bench_grad_cp"]).split(",") if s.strip()]
    warmup, timed = 5, cfg["bench_steps"]
    model.train()
    print(f"[bench] ctx_len={cfg['ctx_len']} sizes={sizes} grad_cp={gcs} warmup={warmup} timed={timed}")
    results = []
    for gc in gcs:
        for b in sizes:
            sampler.micro_bsz = b
            tps = cfg["ctx_len"] * b
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                t0 = None
                x = y = hidden = loss = None
                for i in range(warmup + timed):
                    x, y = sampler.get_batch(i, "cuda")
                    hidden = model.forward_features(x, grad_cp=gc)
                    loss = chunked_ce_loss(hidden.view(-1, cfg["n_embd"]), model.head.weight,
                                           y.reshape(-1), cfg["ce_chunk"])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
                    opt.step()
                    if i == warmup - 1:
                        torch.cuda.synchronize()
                        t0 = time.time()
                torch.cuda.synchronize()
                dt = (time.time() - t0) / timed
            except torch.cuda.OutOfMemoryError:
                print(f"[bench] grad_cp={int(gc)} micro_bsz={b}: OOM -> skipping larger sizes", flush=True)
                # Drop the failed step's tensors before continuing: this frame still holds
                # x/y/hidden/loss, and leaving them alive inflates the NEXT point's
                # peak-memory reading (seen as a bogus 10.2GB reading right after an OOM).
                x = y = hidden = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                break
            vram = torch.cuda.max_memory_allocated() / 1e9
            kt = tps / dt / 1000
            results.append((gc, b, tps, kt, dt * 1000, vram))
            print(f"[bench] grad_cp={int(gc)} micro_bsz={b:3d} tokens/step={tps:6d} {kt:5.2f} kt/s "
                  f"step={dt*1000:7.1f}ms peak_vram={vram:5.2f}GB", flush=True)
    if results:
        base = results[0]
        print(f"[bench] ---- summary (vs grad_cp={int(base[0])} micro_bsz={base[1]}) ----")
        for gc, b, tps, kt, ms, vram in results:
            print(f"[bench] grad_cp={int(gc)} micro_bsz={b:3d}: {kt:5.2f} kt/s = {kt/base[3]-1:+.1%} "
                  f"throughput, {vram:5.2f}GB, {kt*1000*8*3600/1e6:.0f}M tokens per 8h session")


def main():
    cfg = dict(CFG)
    p = argparse.ArgumentParser()
    for k, v in cfg.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    ns = p.parse_args()
    cfg.update(vars(ns))

    assert cfg["ctx_len"] % CHUNK_LEN == 0
    assert cfg["head_size"] == 64, "kernel compiled with _C_=64"
    assert torch.cuda.is_available(), "CUDA GPU required"

    out_dir = cfg["out_dir"] or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./out")
    os.makedirs(out_dir, exist_ok=True)
    dev_name = torch.cuda.get_device_name(0)
    print(f"[env] GPU: {dev_name}, torch {torch.__version__}, out_dir={out_dir}")
    print(f"[cfg] {json.dumps({k: v for k, v in cfg.items()}, default=str)}")

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    write_and_load_kernel(cfg["head_size"], out_dir)

    from types import SimpleNamespace
    margs = SimpleNamespace(n_layer=cfg["n_layer"], n_embd=cfg["n_embd"], vocab_size=cfg["vocab_size"],
                            head_size=cfg["head_size"], dim_att=cfg["n_embd"], bitnet=cfg["bitnet"],
                            deep_emb_dim=cfg["deep_emb_dim"])
    model = SowModel(margs)
    apply_init_weight(model, margs)
    n_params = sum(p.numel() for p in model.parameters())
    n_demb = sum(p.numel() for n, p in model.named_parameters() if ".s_emb" in n)
    mode = "BitNet-ternary (backbone 6x BitLinear)" if cfg["bitnet"] else "fp32 nn.Linear"
    print(f"[model] L{cfg['n_layer']} D{cfg['n_embd']} V{cfg['vocab_size']} = {n_params:,} params "
          f"({n_params*4/1e9:.2f} GB fp32 master) | {mode}")
    if cfg["deep_emb_dim"] > 0:
        print(f"[model] DeepEmbed d={cfg['deep_emb_dim']}: {n_demb:,} lookup params "
              f"({n_demb*4/1e9:.2f} GB weights + {n_demb*4/1e9:.2f} grad + {n_demb*8/1e9:.2f} AdamW), "
              f"backbone = {n_params-n_demb:,}")
    else:
        print("[model] DeepEmbed DISABLED (deep_emb_dim=0) — this is the plain sow-ternary baseline")
    model = model.cuda()

    opt = build_optimizer(model, cfg)

    data_file = find_data_file(cfg)
    if data_file is None and not cfg["smoke"]:
        sys.exit("[data] FATAL: full run requires a real data file (synthetic fallback is smoke-only)")
    sampler = Sampler(data_file, cfg["ctx_len"], cfg["micro_bsz"], cfg["seed"], cfg["vocab_size"])
    tokens_per_step = cfg["ctx_len"] * cfg["micro_bsz"]

    if cfg["bench_bsz"]:
        run_bench(cfg, model, opt, sampler)
        return

    step, tokens_seen = 0, 0
    ck = find_resume_ckpt(cfg, out_dir)
    if ck:
        print(f"[resume] loading {ck}")
        sd = torch.load(ck, map_location="cuda", weights_only=False)
        model.load_state_dict(sd["model"])
        opt.load_state_dict(sd["opt"])
        step, tokens_seen = sd["step"], sd["tokens_seen"]
        try:
            torch.set_rng_state(sd["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in sd["cuda_rng"]])
        except Exception as e:
            print(f"[resume] rng restore skipped: {e}")
        print(f"[resume] step={step} tokens={tokens_seen:,}")

    stop_flag = {"stop": False}
    def on_sigterm(sig, frame):
        print("[signal] SIGTERM/SIGINT -> will checkpoint and exit")
        stop_flag["stop"] = True
    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGINT, on_sigterm)

    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    if use_wandb and not cfg["smoke"]:
        import wandb
        wandb.init(project="sow-deep-embed-ternary-p100", config=cfg)
    else:
        use_wandb = False

    log_path = os.path.join(out_dir, "train_log.csv")
    log_f = open(log_path, "a")
    if log_f.tell() == 0:
        log_f.write("step,loss,lr,kt_s,tokens,vram_gb,elapsed_min\n")

    def print_ternary_report(tag):
        """Prove the STE is live (gotcha #3): a real ternary layer clusters weights
        with a meaningful zero fraction; a silenced quantizer shows ~all nonzero."""
        if not cfg["bitnet"]:
            return
        for name in ["blocks.0.att.key", "blocks.0.ffn.key", f"blocks.{cfg['n_layer']-1}.att.value"]:
            w = dict(model.named_parameters())[name + ".weight"]
            st = ternary_stats(w)
            print(f"[ternary:{tag}] {name}: -1={st['neg']:.2%} 0={st['zero']:.2%} +1={st['pos']:.2%}")

    def print_deepembed_report(tag):
        """Prove DeepEmbed is alive and not collapsing. The failure mode is silent: if s1 or
        s_emb stays at its init the gain stays exactly 1 and the run is just sow-ternary paying
        3.2GB of VRAM for nothing. |s1| growing away from 0 is the signal that it woke up."""
        if cfg["deep_emb_dim"] <= 0:
            return
        for i in [0, cfg["n_layer"] - 1]:
            ffn = model.blocks[i].ffn
            g = ffn.gain_stat
            gs = (f"gain mean={g[0]:.3f} |mean|={g[1]:.3f} min={g[2]:.3f} max={g[3]:.3f}"
                  if g is not None else "gain n/a (no stat step yet)")
            print(f"[deepembed:{tag}] blocks.{i}.ffn: |s1|={ffn.s1.norm():.4f} |s2|={ffn.s2.norm():.4f} "
                  f"|s_emb|={ffn.s_emb.weight.norm():.2f} |s_emb_x|={ffn.s_emb_x.weight.norm():.4f} | {gs}")

    print_ternary_report("init")
    print_deepembed_report("init")

    max_steps = step + cfg["smoke_steps"] if cfg["smoke"] else 10 ** 12
    t_start = time.time()
    t_last_ckpt = t_start
    t_last = time.time()
    loss_ema, kt_ema = None, None
    first_loss = None
    model.train()

    while step < max_steps:
        elapsed_min = (time.time() - t_start) / 60
        if elapsed_min > cfg["time_budget_min"] or stop_flag["stop"]:
            print(f"[exit] time budget ({elapsed_min:.1f} min) or signal")
            break
        if cfg["exit_tokens"] > 0 and tokens_seen >= cfg["exit_tokens"]:
            print(f"[exit] reached exit_tokens={cfg['exit_tokens']:,}")
            break

        lr = lr_at(step, tokens_seen, cfg, tokens_per_step)
        for g in opt.param_groups:
            g["lr"] = lr * g["my_lr_scale"]

        # collect DeepEmbed gain stats only on steps we are about to log (see DEEP_EMB_STATS)
        will_log = (step + 1) % 20 == 0 or (cfg["smoke"] and (step + 1) % 10 == 0)
        DEEP_EMB_STATS["on"] = cfg["deep_emb_dim"] > 0 and will_log

        x, y = sampler.get_batch(step, "cuda")
        hidden = model.forward_features(x, grad_cp=cfg["grad_cp"])
        loss = chunked_ce_loss(hidden.view(-1, cfg["n_embd"]), model.head.weight, y.reshape(-1), cfg["ce_chunk"])

        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
        opt.step()

        step += 1
        tokens_seen += tokens_per_step
        lv = loss.item()
        if first_loss is None:
            first_loss = lv
            print(f"[train] first loss {lv:.4f} (expect ~{math.log(cfg['vocab_size']):.2f})")
        loss_ema = lv if loss_ema is None else 0.95 * loss_ema + 0.05 * lv

        t_now = time.time()
        kt = tokens_per_step / max(1e-9, t_now - t_last) / 1000
        t_last = t_now
        if step > 2:
            kt_ema = kt if kt_ema is None else 0.9 * kt_ema + 0.1 * kt

        if step % 20 == 0 or (cfg["smoke"] and step % 10 == 0):
            vram = torch.cuda.max_memory_allocated() / 1e9
            msg = f"step {step} loss {loss_ema:.4f} lr {lr:.2e} {kt_ema or 0:.2f} kt/s tokens {tokens_seen/1e6:.1f}M vram {vram:.1f}GB elapsed {elapsed_min:.1f}min"
            g = model.blocks[-1].ffn.gain_stat if cfg["deep_emb_dim"] > 0 else None
            if g is not None:
                msg += f" | demb gain {g[0]:.3f} [{g[2]:.2f},{g[3]:.2f}] |s1| {model.blocks[-1].ffn.s1.norm():.4f}"
            print(msg, flush=True)
            log_f.write(f"{step},{loss_ema:.4f},{lr:.3e},{kt_ema or 0:.2f},{tokens_seen},{vram:.2f},{elapsed_min:.2f}\n")
            log_f.flush()
            if use_wandb:
                import wandb
                wandb.log({"loss": loss_ema, "lr": lr, "kt/s": kt_ema or 0, "Mtokens": tokens_seen / 1e6}, step=step)

        if not cfg["smoke"] and (time.time() - t_last_ckpt) / 60 > cfg["ckpt_every_min"]:
            save_ckpt(out_dir, model, opt, step, tokens_seen, cfg)
            t_last_ckpt = time.time()

    # final saves
    if not cfg["smoke"]:
        save_ckpt(out_dir, model, opt, step, tokens_seen, cfg)
        atomic_save(model.state_dict(), os.path.join(out_dir, "sow-deepembed-ternary-final.pth"))
        print(f"[final] weights -> {os.path.join(out_dir, 'sow-deepembed-ternary-final.pth')}")
    log_f.close()

    print_ternary_report("final")
    print_deepembed_report("final")
    total_min = (time.time() - t_start) / 60
    print(f"[done] steps={step} tokens={tokens_seen:,} elapsed={total_min:.1f}min avg={kt_ema or 0:.2f}kt/s")
    if cfg["smoke"]:
        vram = torch.cuda.max_memory_allocated() / 1e9
        ok = first_loss is not None and loss_ema is not None and loss_ema < first_loss - 0.5
        print(f"[smoke] first_loss={first_loss:.3f} last_ema={loss_ema:.3f} kt/s={kt_ema or 0:.2f} vram={vram:.1f}GB")
        print(f"[smoke] LOSS DECREASING: {'OK' if ok else 'FAIL'}")
        # 9h session estimate at measured throughput
        if kt_ema:
            usable_h = 8.0  # 9h minus compile/setup/save margin
            est = kt_ema * 1000 * usable_h * 3600
            print(f"[smoke] estimated tokens in {usable_h}h usable: {est/1e6:.0f}M -> suggest exit_tokens={int(est)}")

if __name__ == "__main__":
    main()
