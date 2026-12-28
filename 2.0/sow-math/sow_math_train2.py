########################################################################################################
# sow-math v2 — memory-lean trainer: Adafactor + gradient accumulation, for models that do NOT fit
# under the v1 fp32-AdamW ceiling.
#
# v1's ceiling is set by AdamW fp32 keeping 16 B/param (w 4 + g 4 + exp_avg 4 + exp_avg_sq 4)
# -> ~830M params on a 16GB card, whatever the shape. v2 keeps the model math IDENTICAL (the CUDA WKV
# kernel, SowModel, apply_init_weight and chunked_ce_loss below are a verbatim copy of
# sow_math_train.py) and only changes the optimiser + harness:
#
#   adamw      16 B/param   v1 reference
#   adafactor  12 B/param   factored 2nd moment + fp32 first moment   (adafactor_beta1=0.9)
#   adafactor   8 B/param   factored 2nd moment only                  (adafactor_beta1=0.0, default)
#
# so the same 15GB reaches ~1.1G / ~1.66G params instead of ~830M. That buys SIZE, not speed: an
# equal-token step costs the same, and dropping the first moment costs quality — so measure both
# (bench sweeps optimiser x shape, and the planner prints bytes/param as a parameter).
#
# micro_bsz=1 + grad_accum is the other half: activation memory scales with micro_bsz * ctx_len
# (planner: alpha * L * B * T * C), so keeping B=1 is what makes long ctx affordable, and the
# accumulation restores the effective batch in tokens.
#
# On Kaggle this runs as a script kernel with no argv; scripts/push_kernel.py --script rewrites CFG.
########################################################################################################

# ==== CFG (rewritten by scripts/push_kernel.py — keep one assignment per line) ====
CFG = dict(
    smoke=True,              # True: bounded run of smoke_steps, no checkpoints written
    smoke_steps=150,
    data_file="",            # "" = auto-discover (/kaggle/input/**/*.bin or ./data_pkg/*.bin)
    ctx_len=2048,            # activation ~ micro_bsz * ctx_len — keep micro_bsz=1 and grad_cp=True
    micro_bsz=1,             # B=1 on purpose: the activation term is linear in micro_bsz
    grad_accum=8,            # effective batch = micro_bsz * grad_accum * ctx_len tokens/step
    n_layer=20,              # D2048/L20 = 1,320M params (v1's 191M needs 12x less memory)
    n_embd=2048,
    vocab_size=65536,
    head_size=64,            # the CUDA kernel is compiled with _C_=64 — do not change
    tie_embeddings=False,    # True: head shares emb.weight, saving vocab_size * n_embd params
    optimizer="adafactor",   # "adafactor" | "adamw" | "muon" | "muon_adafactor" (Muon on 2D
                             # att/ffn weights + Adafactor on the rest)
    lr_init=6e-4,
    lr_final=6e-5,
    warmup_steps=100,
    beta1=0.9,               # AdamW betas (ignored by adafactor)
    beta2=0.99,
    adam_eps=1e-18,
    adafactor_beta1=0.0,     # 0.0 = no first moment (8 B/param); 0.9 = full fp32 moment (12 B/param)
    adafactor_eps=1e-30,
    adafactor_clip=1.0,      # update RMS clip
    adafactor_decay=-0.8,    # cumulative-decay exponent for the factored 2nd moment
    weight_decay=0.1,
    grad_clip=1.0,
    grad_cp=True,            # mandatory at long ctx: activation term is ~34x cheaper with recompute
    muon_lr=0.02,            # only used when optimizer="muon"
    muon_momentum=0.95,
    ns_steps=5,
    exit_tokens=0,           # 0 = constant lr after warmup; else TOTAL multi-session budget
    time_budget_min=25,
    ckpt_every_min=30,
    keep_prev=False,
    ce_chunk=2048,           # logits chunk = ce_chunk x vocab x 4B = 512MB at vocab 65536
    seed=42,
    out_dir="",              # "" = /kaggle/working if present else ./out
    resume="none",
    wandb_key="",            # WANDB_API_KEY; falls back to the env var. "" = no wandb
    wandb_project="sow-math-p100",
    wandb_run_name="",
    bench_shapes="",         # e.g. "768x12,1536x20,2048x20" -> sweep "n_embd x n_layer", then exit
    bench_optim="adafactor,adamw",
    bench_ctx=2048,
    bench_micro_bsz=1,
    bench_grad_cp=True,
    bench_steps=10,
    plan=False,              # True: print the shape/VRAM table at several bytes/param, then exit
    vram_budget_gb=15.0,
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


ensure_compatible_torch()

import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.checkpoint import checkpoint as ckpt_fn
from torch.utils.cpp_extension import load

########################################################################################################
# CUDA sources for the sow_recurrence kernel (mirrored in cuda/sow_recurrence_cuda.cu + _op.cpp)
########################################################################################################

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

########################################################################################################
# Model — pure PyTorch modules, LM-sized
########################################################################################################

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
            self.receptance = nn.Linear(C, C, bias=False)
            self.key = nn.Linear(C, C, bias=False)
            self.value = nn.Linear(C, C, bias=False)
            self.output = nn.Linear(C, C, bias=False)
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


class SowChannelMix(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)
            ddd = torch.ones(1, 1, args.n_embd)
            for i in range(args.n_embd):
                ddd[0, 0, i] = i / args.n_embd
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4))

        self.key = nn.Linear(args.n_embd, args.n_embd * 4, bias=False)
        self.value = nn.Linear(args.n_embd * 4, args.n_embd, bias=False)

        self.key.weight.data.uniform_(-0.5 / (args.n_embd ** 0.5), 0.5 / (args.n_embd ** 0.5))
        self.value.weight.data.zero_()

    def forward(self, x):
        xx = F.pad(x, (0, 0, 1, -1)) - x
        k = x + xx * self.x_k
        k = torch.relu(self.key(k)) ** 2
        return self.value(k)


class Block(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(args.n_embd)
        self.ln2 = nn.LayerNorm(args.n_embd)
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(args.n_embd)
        self.att = SowTimeMix(args, layer_id)
        self.ffn = SowChannelMix(args, layer_id)

    def forward(self, x, v_first):
        if self.layer_id == 0:
            x = self.ln0(x)
        x_attn, v_first = self.att(self.ln1(x), v_first)
        x = x + x_attn
        x = x + self.ffn(self.ln2(x))
        return x, v_first


class SowModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.emb = nn.Embedding(args.vocab_size, args.n_embd)
        self.blocks = nn.ModuleList([Block(args, i) for i in range(args.n_layer)])
        self.ln_out = nn.LayerNorm(args.n_embd)
        self.head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

    def forward_features(self, idx, grad_cp=True):
        x = self.emb(idx)
        v_first = torch.empty_like(x)
        for block in self.blocks:
            if grad_cp and self.training:
                x, v_first = ckpt_fn(block, x, v_first, use_reentrant=False)
            else:
                x, v_first = block(x, v_first)
        return self.ln_out(x)


@torch.no_grad()
def apply_init_weight(model, args):
    """Reference weight initialisation for the sow backbone.
    Module __init__ already sets x_*, w0/w1/w2, a*, v*, g*, k_k, k_a, r_k, LNs,
    att.output=0, ffn.value=0 — here we set the remaining official rules."""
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


########################################################################################################
# Loss: chunked CE + L2Wrap-equivalent aux loss (0.5*1e-4*max_logit^2, same gradient as official L2Wrap)
########################################################################################################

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

import gc

########################################################################################################
# fp32 VRAM planner — same calibrated model as v1, but bytes/param is an ARGUMENT
########################################################################################################
# v1 fit 6 real P100 training steps at L12/D768, ctx512 (forward + chunked CE + backward + clip +
# AdamW fp32) and separates into:  peak = 1.74GB + 16*P/1e9 + alpha(grad_cp) * L*B*T*C
# with alpha(False)=1.7908e-7, alpha(True)=5.2982e-9. The 1.74GB is CUDA context + cuBLAS workspace
# + the CE logit chunk + fragmentation. Here the 16 is replaced by the optimiser's real cost:
#   adamw 16 | adafactor w/ first moment 12 | adafactor factored-only 8 | +fp32 master 4 each.
# NOTE: alpha was fit at C=768; extrapolating to C=2048 is an extrapolation, so bench before trusting.

PLANNER_OVERHEAD_GB = 1.74
PLANNER_ALPHA = {False: 1.7908e-7, True: 5.2982e-9}
P100_FP32_TFLOPS = 9.3e12
P100_EFFICIENCY = 0.694
ADD8M_EPOCH_TOKENS = 145_479_034
BPP = {"adamw": 16, "adafactor": 12, "adafactor_nom": 8, "adafactor_fp16": 6}


def lora_dims(n_embd):
    root = math.sqrt(n_embd)
    def bucket(coef):
        return max(32, int(round(coef * root / 32)) * 32)
    return bucket(2.5), bucket(2.5), bucket(1.7), bucket(5)


def n_params(n_layer, n_embd, vocab_size, tie=False):
    d_decay, d_aaa, d_mv, d_gate = lora_dims(n_embd)
    per_layer = 12 * n_embd ** 2 + 19 * n_embd + 2 * n_embd * (d_decay + d_aaa + d_mv + d_gate)
    head = vocab_size * n_embd if tie else 2 * vocab_size * n_embd
    return n_layer * per_layer + head + 4 * n_embd


def predict_peak_gb(n_layer, n_embd, vocab_size, ctx_len, micro_bsz, grad_cp, bpp, tie=False):
    return (PLANNER_OVERHEAD_GB
            + bpp * n_params(n_layer, n_embd, vocab_size, tie) / 1e9
            + PLANNER_ALPHA[bool(grad_cp)] * n_layer * micro_bsz * ctx_len * n_embd)


def largest_fit(bpp, vocab_size, ctx_len, micro_bsz, grad_cp, budget_gb, tie=False):
    """(n_embd, n_layer, params) for the widest n_embd whose deepest n_layer still fits."""
    best = None
    for n_embd in (512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096):
        n_layer = 1
        while predict_peak_gb(n_layer + 1, n_embd, vocab_size, ctx_len, micro_bsz, grad_cp, bpp, tie) <= budget_gb:
            n_layer += 1
        if n_layer < 2:
            continue
        p = n_params(n_layer, n_embd, vocab_size, tie)
        cand = (n_embd, n_layer, p)
        if best is None or p > best[2]:
            best = cand
    return best


def print_plan(cfg):
    budget = cfg["vram_budget_gb"]
    print(f"[plan] budget {budget:.2f}GB | ctx {cfg['ctx_len']} | micro_bsz {cfg['micro_bsz']} | "
          f"grad_accum {cfg['grad_accum']} | vocab {cfg['vocab_size']} | tie {cfg['tie_embeddings']} | "
          f"grad_cp {cfg['grad_cp']}")
    for label, bpp in BPP.items():
        maxP = (budget - PLANNER_OVERHEAD_GB) * 1e9 / bpp
        fit = largest_fit(bpp, cfg["vocab_size"], cfg["ctx_len"], cfg["micro_bsz"],
                          cfg["grad_cp"], budget, cfg["tie_embeddings"])
        shape = f"D{fit[0]}/L{fit[1]} = {fit[2]/1e6:.0f}M" if fit else "(none)"
        print(f"[plan] {label:14s} {bpp:2d} B/param -> cap {maxP/1e6:6.0f}M, biggest reachable {shape}")
    print(f"[plan] {'shape':>14} {'params':>9} " + " ".join(f"{k:>14}" for k in BPP))
    for tok in str(cfg["bench_shapes"] + "," + f"{cfg['n_embd']}x{cfg['n_layer']}").split(","):
        tok = tok.strip()
        if not tok:
            continue
        C, L = (int(v) for v in tok.lower().split("x"))
        P = n_params(L, C, cfg["vocab_size"], cfg["tie_embeddings"])
        cells = []
        for k, bpp in BPP.items():
            pk = predict_peak_gb(L, C, cfg["vocab_size"], cfg["ctx_len"], cfg["micro_bsz"],
                                 cfg["grad_cp"], bpp, cfg["tie_embeddings"])
            cells.append(f"{pk:6.2f}GB {'OK' if pk <= budget else 'NO':>2}")
        print(f"[plan] {f'D{C}/L{L}':>14} {P/1e6:>7.0f}M " + " ".join(f"{c:>14}" for c in cells))
    print("[plan] predictions only — confirm with bench_shapes on the real card")


########################################################################################################
# Optimisers: Adafactor (factored 2nd moment) + AdamW + Muon
########################################################################################################

_ADAF_SCRATCH = {"t": None}


def _ada_scratch(shape, device):
    """One reusable full-size fp32 scratch buffer. The factored update never needs to materialise
    the (r,c) second moment: up_ij = grad_ij * sqrt(sum(row)/row_i) / sqrt(col_j), so a single
    buffer holds grad^2 and is then overwritten with the update."""
    t = _ADAF_SCRATCH["t"]
    if t is None or t.shape != torch.Size(shape) or t.device != device:
        t = torch.empty(shape, dtype=torch.float32, device=device)
        _ADAF_SCRATCH["t"] = t
    return t


class Adafactor(torch.optim.Optimizer):
    """Adafactor memory only: for >=2D params the second moment is stored factored, as a row vector
    (r entries) and a column vector (c entries) instead of the full r*c matrix, so v̂_ij is
    row_i * col_j / sum(row). 1D params keep a full second moment. With beta1=0 there is no first
    moment at all, which is what takes the optimiser from AdamW's 8 B/param down to ~0.02 B/param."""

    def __init__(self, params, lr=1e-3, eps=1e-30, clip_threshold=1.0, decay_rate=-0.8,
                 beta1=0.0, weight_decay=0.0):
        defaults = dict(lr=lr, eps=eps, clip_threshold=clip_threshold, decay_rate=decay_rate,
                        beta1=beta1, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            b1 = group["beta1"] if group["beta1"] and group["beta1"] > 0 else None
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            clip, dr = group["clip_threshold"], group["decay_rate"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                factored = g.ndim >= 2
                if len(st) == 0:
                    st["step"] = 0
                    if b1 is not None:
                        st["exp_avg"] = torch.zeros_like(g, dtype=torch.float32)
                    if factored:
                        st["sq_row"] = torch.zeros(g.shape[:-1], dtype=torch.float32, device=g.device)
                        st["sq_col"] = torch.zeros(g.shape[:-2] + g.shape[-1:], dtype=torch.float32,
                                                   device=g.device)
                    else:
                        st["sq"] = torch.zeros_like(g, dtype=torch.float32)
                st["step"] += 1
                grad = g.float()                      # no copy when p is already fp32
                if b1 is not None:
                    m = st["exp_avg"]
                    m.lerp_(grad, 1 - b1)
                    grad = m
                beta2t = 1.0 - st["step"] ** dr
                upd = _ada_scratch(grad.shape, grad.device)
                if factored:
                    row, col = st["sq_row"], st["sq_col"]
                    torch.mul(grad, grad, out=upd)    # upd = grad^2, then reduced to row/col
                    row.mul_(1 - beta2t).add_(beta2t * upd.mean(dim=-1))
                    col.mul_(1 - beta2t).add_(beta2t * upd.mean(dim=-2))
                    a = (row.sum() / (row + eps)).sqrt()
                    b = (col + eps).rsqrt()
                    torch.mul(grad, a.unsqueeze(-1), out=upd)   # reuse the scratch
                    upd.mul_(b.unsqueeze(-2))
                else:
                    v = st["sq"]
                    v.mul_(1 - beta2t).add_(beta2t * grad.pow(2))
                    torch.mul(grad, (v + eps).rsqrt(), out=upd)
                upd.div_(torch.clamp(upd.norm() / math.sqrt(upd.numel()) / clip, min=1.0))
                if wd > 0:
                    p.mul_(1 - lr * wd)
                p.add_(upd, alpha=-lr)


_NS_BUFS = {}

def _ns_buf(slot, shape, dtype, device):
    key = (slot, shape, dtype, device)
    b = _NS_BUFS.get(key)
    if b is None:
        b = torch.empty(shape, dtype=dtype, device=device)
        _NS_BUFS[key] = b
    return b


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = G.size(0) > G.size(1)
    X = G.mT if transposed else G
    X = X / (X.norm() + eps)
    r = X.size(0)
    A = _ns_buf(0, (r, r), X.dtype, X.device)
    A2 = _ns_buf(1, (r, r), X.dtype, X.device)
    for _ in range(steps):
        torch.mm(X, X.mT, out=A)
        torch.mm(A, A, out=A2)
        X = a * X + (b * A + c * A2) @ X
    return X.mT if transposed else X


class MuonSingle(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0.0, momentum=0.95, nesterov=True, ns_steps=5):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                        nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(g)
                buf = st["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp_(buf, group["momentum"]) if group["nesterov"] else buf
                g = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(g, alpha=-group["lr"] * max(1, p.size(-2) / p.size(-1)) ** 0.5)


class CompositeOptimizer:
    def __init__(self, opts):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return {"composite": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, sd):
        for o, s in zip(self.opts, sd["composite"]):
            o.load_state_dict(s)


def _muon_eligible(n, p):
    return p.ndim == 2 and n.endswith(".weight") and "emb." not in n and "head." not in n


def plan_bpp(model, cfg):
    """Actual bytes/param the chosen optimiser will keep, from the real parameter partition."""
    total = sum(p.numel() for p in model.parameters())
    if total == 0:
        return 8
    name = str(cfg["optimizer"]).lower()
    if name.startswith("muon"):
        muon_n = sum(p.numel() for n, p in model.named_parameters() if _muon_eligible(n, p))
        rest_bpp = 16 if name == "muon" else (12 if cfg["adafactor_beta1"] > 0 else 8)
        return (muon_n * 12 + (total - muon_n) * rest_bpp) / total
    if name == "adamw":
        return 16
    return 12 if cfg["adafactor_beta1"] > 0 else 8


def build_optimizer(model, cfg):
    name = str(cfg.get("optimizer", "adafactor")).lower()
    use_muon = name in ("muon", "muon_adafactor")
    # "muon" drives everything else with AdamW; "muon_adafactor" drives it with Adafactor, which is
    # the only way Muon can coexist with a v2-sized model: Muon's momentum costs 4 B/param on ~76%
    # of the params here, and Adafactor's factored moment costs ~0.1 B/param on the rest.
    rest = {"muon": "adamw", "muon_adafactor": "adafactor"}.get(name, name)
    lr_decay, lr_1x, lr_2x, muon = [], [], [], []
    for n, p in model.named_parameters():
        if use_muon and _muon_eligible(n, p):
            muon.append(p)
        elif "att.w0" in n:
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
    groups = [g for g in groups if g["params"]]
    print(f"[opt] {name}: 1x={sum(p.numel() for p in lr_1x):,} 2x={sum(p.numel() for p in lr_2x):,} "
          f"decay={sum(p.numel() for p in lr_decay):,} muon={sum(p.numel() for p in muon):,}")
    if rest == "adamw":
        core = torch.optim.AdamW(groups, lr=cfg["lr_init"], betas=(cfg["beta1"], cfg["beta2"]),
                                 eps=cfg["adam_eps"], weight_decay=0.0, amsgrad=False)
    elif rest == "adafactor":
        core = Adafactor(groups, lr=cfg["lr_init"], eps=cfg["adafactor_eps"],
                         clip_threshold=cfg["adafactor_clip"], decay_rate=cfg["adafactor_decay"],
                         beta1=cfg["adafactor_beta1"], weight_decay=0.0)
    else:
        raise SystemExit(f"unknown optimizer {name!r}")
    if not use_muon or not muon:
        return core
    muon_opt = MuonSingle(
        [{"params": muon, "weight_decay": cfg["weight_decay"],
          "my_lr_scale": cfg["muon_lr"] / cfg["lr_init"]}],
        lr=cfg["muon_lr"], weight_decay=cfg["weight_decay"],
        momentum=cfg["muon_momentum"], nesterov=True, ns_steps=cfg["ns_steps"])
    return CompositeOptimizer([core, muon_opt])


def lr_at(step, tokens_seen, cfg, tokens_per_step):
    lr = cfg["lr_init"]
    if cfg["exit_tokens"] > 0:
        warmup_tokens = cfg["warmup_steps"] * tokens_per_step
        progress = (tokens_seen - warmup_tokens) / max(1, cfg["exit_tokens"] - warmup_tokens)
        progress = max(0.0, min(1.0, progress))
        f = cfg["lr_final"] / cfg["lr_init"]
        lr = cfg["lr_init"] * ((0.5 + f / 2) + (0.5 - f / 2) * math.cos(math.pi * progress))
    if step < cfg["warmup_steps"]:
        lr = lr * (0.01 + 0.99 * step / cfg["warmup_steps"])
    return lr


########################################################################################################
# Data — same deterministic memmap sampler as v1
########################################################################################################

class Sampler:
    def __init__(self, data_file, ctx_len, micro_bsz, seed, vocab_size):
        self.synthetic = data_file is None
        if self.synthetic:
            print("[data] NO data file found -> synthetic repeating pattern (throughput/sanity only)")
            rng = np.random.default_rng(seed)
            pattern = rng.integers(1, min(vocab_size, 60000), size=4099, dtype=np.uint16)
            self.data = np.tile(pattern, 3000)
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
        return t[:, :-1].to(device, non_blocking=True), t[:, 1:].to(device, non_blocking=True)


def find_data_file(cfg):
    if os.path.isdir("/kaggle/input"):
        print(f"[data] /kaggle/input tree: {glob.glob('/kaggle/input/**/*', recursive=True)[:30]}")
    if cfg["data_file"] and cfg["data_file"] != "none":
        return cfg["data_file"]
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    for pat in ["/kaggle/input/**/*.bin", os.path.join(here, "*.bin"),
                os.path.join(here, "data_pkg*", "*.bin"), "./*.bin"]:
        cands += glob.glob(pat, recursive=True)
    cands = [c for c in cands if os.path.getsize(c) > 1_000_000]
    if cands:
        cands.sort(key=os.path.getsize, reverse=True)
        return cands[0]
    return None


########################################################################################################
# Model build + bench (shape x optimiser)
########################################################################################################

def build_model(cfg, n_layer=None, n_embd=None):
    from types import SimpleNamespace
    n_layer = cfg["n_layer"] if n_layer is None else n_layer
    n_embd = cfg["n_embd"] if n_embd is None else n_embd
    margs = SimpleNamespace(n_layer=n_layer, n_embd=n_embd, vocab_size=cfg["vocab_size"],
                            head_size=cfg["head_size"], dim_att=n_embd)
    model = SowModel(margs)
    if cfg["tie_embeddings"]:
        model.head.weight = model.emb.weight
    apply_init_weight(model, margs)
    return model


def run_bench(cfg, sampler, wb=None):
    shapes = []
    for tok in str(cfg["bench_shapes"]).split(","):
        tok = tok.strip()
        if tok:
            C, L = (int(v) for v in tok.lower().split("x"))
            shapes.append((C, L))
    onames = [s.strip() for s in str(cfg["bench_optim"]).split(",") if s.strip()]
    warmup, timed = 3, cfg["bench_steps"]
    results = []
    print(f"[bench] shapes={shapes} optim={onames} ctx={cfg['bench_ctx']} "
          f"micro_bsz={cfg['bench_micro_bsz']} grad_cp={cfg['bench_grad_cp']} warmup={warmup} timed={timed}")
    for oname in onames:
        for (C, L) in shapes:
            c2 = dict(cfg)
            c2["optimizer"] = oname
            try:
                model = build_model(c2, n_layer=L, n_embd=C).cuda()
            except torch.cuda.OutOfMemoryError:
                print(f"[bench] {oname:9s} D{C}/L{L}: OOM building model", flush=True)
                torch.cuda.empty_cache()
                gc.collect()
                continue
            P = sum(p.numel() for p in model.parameters())
            opt = build_optimizer(model, c2)
            sampler.micro_bsz = cfg["bench_micro_bsz"]
            sampler.ctx_len = cfg["bench_ctx"]
            tps = cfg["bench_ctx"] * cfg["bench_micro_bsz"]
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                t0 = None
                x = y = hidden = loss = None
                for i in range(warmup + timed):
                    x, y = sampler.get_batch(i, "cuda")
                    hidden = model.forward_features(x, grad_cp=cfg["bench_grad_cp"])
                    loss = chunked_ce_loss(hidden.view(-1, C), model.head.weight, y.reshape(-1), cfg["ce_chunk"])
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
                print(f"[bench] {oname:9s} D{C}/L{L} ({P/1e6:.0f}M): OOM at the step", flush=True)
                x = y = hidden = loss = None
                del model, opt
                torch.cuda.empty_cache()
                gc.collect()
                continue
            vram = torch.cuda.max_memory_allocated() / 1e9
            kt = tps / dt / 1000
            results.append((oname, C, L, P, tps, kt, dt * 1000, vram))
            print(f"[bench] {oname:9s} D{C}/L{L} {P/1e6:6.0f}M tok/step={tps:6d} {kt:5.2f} kt/s "
                  f"step={dt*1000:8.1f}ms peak_vram={vram:5.2f}GB", flush=True)
            if wb:
                wb.log({"bench/kt_s": kt, "bench/step_ms": dt * 1000, "bench/peak_vram_gb": vram,
                        "bench/params_M": P / 1e6, "bench/optimizer": oname,
                        "bench/n_embd": C, "bench/n_layer": L}, step=len(results))
            x = y = hidden = loss = None
            del model, opt
            torch.cuda.empty_cache()
            gc.collect()
    if results:
        print("[bench] ---- summary ----")
        for oname, C, L, P, tps, kt, ms, vram in results:
            print(f"[bench] {oname:9s} D{C}/L{L} {P/1e6:6.0f}M: {kt:5.2f} kt/s, {ms:8.1f}ms, "
                  f"{vram:5.2f}GB, {kt*1000*3600/1e6:.0f}M tok/h")
        by = {(o, C, L): (kt, vram) for o, C, L, P, tps, kt, ms, vram in results}
        for (C, L) in shapes:
            a, c = by.get(("adamw", C, L)), by.get(("adafactor", C, L))
            if a and c:
                print(f"[bench] adafactor vs adamw D{C}/L{L}: {c[0]/a[0]-1:+.1%} kt/s, "
                      f"{c[1]-a[1]:+.2f}GB peak")


########################################################################################################
# Checkpointing + wandb
########################################################################################################

def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=True):
    path = os.path.join(out_dir, "ckpt_latest.pt")
    if keep_prev and os.path.exists(path):
        os.replace(path, os.path.join(out_dir, "ckpt_prev.pt"))
    atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                 "tokens_seen": tokens_seen, "cfg": {k: v for k, v in cfg.items()},
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all()}, path)
    print(f"[ckpt] saved step={step} tokens={tokens_seen:,} -> {path}")


def find_resume_ckpt(cfg, out_dir):
    if cfg["resume"] == "none":
        return None
    if cfg["resume"]:
        return cfg["resume"]
    cands = glob.glob("/kaggle/input/**/ckpt_latest.pt", recursive=True) + \
        [os.path.join(out_dir, "ckpt_latest.pt")]
    cands = [c for c in cands if os.path.exists(c)]
    return cands[0] if cands else None


def init_wandb(cfg, tag=""):
    key = cfg.get("wandb_key") or os.environ.get("WANDB_API_KEY", "")
    if not key:
        return None
    os.environ["WANDB_API_KEY"] = key
    try:
        import wandb
    except ImportError:
        print("[wandb] pip install wandb ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wandb"])
        import wandb
    name = cfg.get("wandb_run_name") or tag or None
    wandb.init(project=cfg.get("wandb_project") or "sow-math-p100", name=name,
               config={k: v for k, v in cfg.items() if k != "wandb_key"})
    print(f"[wandb] run '{name}' -> project {cfg.get('wandb_project')}")
    return wandb


########################################################################################################
# Main
########################################################################################################

def main():
    cfg = dict(CFG)
    p = argparse.ArgumentParser()
    for k, v in cfg.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    cfg.update(vars(p.parse_args()))

    assert cfg["ctx_len"] % CHUNK_LEN == 0
    assert cfg["ctx_len"] % 16 == 0
    assert cfg["head_size"] == 64, "kernel compiled with _C_=64"

    if cfg["plan"]:
        print_plan(cfg)
        return
    assert torch.cuda.is_available(), "CUDA GPU required"

    out_dir = cfg["out_dir"] or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./out2")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[env] GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, out_dir={out_dir}")
    print(f"[cfg] {json.dumps({k: v for k, v in cfg.items()}, default=str)}")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    write_and_load_kernel(cfg["head_size"], out_dir)

    data_file = find_data_file(cfg)
    if data_file is None and not cfg["smoke"]:
        sys.exit("[data] FATAL: full run requires a real data file")
    sampler = Sampler(data_file, cfg["ctx_len"], cfg["micro_bsz"], cfg["seed"], cfg["vocab_size"])
    tokens_per_step = cfg["ctx_len"] * cfg["micro_bsz"] * cfg["grad_accum"]

    wb = init_wandb(cfg, tag=f"{cfg['optimizer']}-{'bench' if cfg['bench_shapes'] else ('smoke' if cfg['smoke'] else 'train')}")
    if cfg["bench_shapes"]:
        # The bench builds (and frees) its own model per shape. Never materialise the CFG shape
        # first: its fp32 weights would sit on the card and silently inflate every later peak
        # reading by exactly n_params*4 bytes.
        run_bench(cfg, sampler, wb)
        if wb:
            wb.finish()
        return

    model = build_model(cfg)
    n_param_total = sum(p.numel() for p in model.parameters())
    memo_bpp = plan_bpp(model, cfg)
    pred_peak = predict_peak_gb(cfg["n_layer"], cfg["n_embd"], cfg["vocab_size"], cfg["ctx_len"],
                                cfg["micro_bsz"], cfg["grad_cp"], memo_bpp, cfg["tie_embeddings"])
    print(f"[model] L{cfg['n_layer']} D{cfg['n_embd']} V{cfg['vocab_size']}"
          f"{' tied' if cfg['tie_embeddings'] else ''} = {n_param_total:,} params "
          f"({n_param_total*4/1e9:.2f} GB fp32) | planner {cfg['optimizer']}@{memo_bpp}B "
          f"peak {pred_peak:.2f}GB vs budget {cfg['vram_budget_gb']:.2f}GB")
    if pred_peak > cfg["vram_budget_gb"]:
        print(f"[model] WARNING: predicted peak {pred_peak:.2f}GB is over vram_budget_gb="
              f"{cfg['vram_budget_gb']:.2f}GB")
    model = model.cuda()

    opt = build_optimizer(model, cfg)
    step, tokens_seen = 0, 0
    ck = find_resume_ckpt(cfg, out_dir)
    if ck:
        print(f"[resume] loading {ck}")
        sd = torch.load(ck, map_location="cuda", weights_only=False)
        model.load_state_dict(sd["model"])
        opt.load_state_dict(sd["opt"])
        step, tokens_seen = sd["step"], sd["tokens_seen"]
        print(f"[resume] step={step} tokens={tokens_seen:,}")

    stop_flag = {"stop": False}
    def on_sigterm(sig, frame):
        print("[signal] SIGTERM/SIGINT -> will checkpoint and exit")
        stop_flag["stop"] = True
    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGINT, on_sigterm)

    log_path = os.path.join(out_dir, "train_log.csv")
    log_f = open(log_path, "a")
    if log_f.tell() == 0:
        log_f.write("step,loss,lr,kt_s,tokens,vram_gb,elapsed_min\n")

    max_steps = step + cfg["smoke_steps"] if cfg["smoke"] else 10 ** 12
    t_start = time.time()
    t_last_ckpt, t_last = t_start, time.time()
    loss_ema, kt_ema, first_loss = None, None, None
    batch_idx = 0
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

        opt.zero_grad(set_to_none=True)
        run_loss = None
        for _ in range(cfg["grad_accum"]):
            x, y = sampler.get_batch(batch_idx, "cuda")
            batch_idx += 1
            hidden = model.forward_features(x, grad_cp=cfg["grad_cp"])
            loss = chunked_ce_loss(hidden.view(-1, cfg["n_embd"]), model.head.weight,
                                   y.reshape(-1), cfg["ce_chunk"]) / cfg["grad_accum"]
            loss.backward()
            run_loss = loss.detach() if run_loss is None else run_loss + loss.detach()
        clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
        opt.step()

        step += 1
        tokens_seen += tokens_per_step
        lv = run_loss.item()
        if first_loss is None:
            first_loss = lv
            print(f"[train] first loss {lv:.4f} (expect ~{math.log(cfg['vocab_size']):.2f})")
        loss_ema = lv if loss_ema is None else 0.95 * loss_ema + 0.05 * lv

        t_now = time.time()
        kt = tokens_per_step / max(1e-9, t_now - t_last) / 1000
        t_last = t_now
        if step > 2:
            kt_ema = kt if kt_ema is None else 0.9 * kt_ema + 0.1 * kt

        if step % 10 == 0:
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {step} loss {loss_ema:.4f} lr {lr:.2e} {kt_ema or 0:.2f} kt/s "
                  f"tokens {tokens_seen/1e6:.1f}M vram {vram:.1f}GB elapsed {elapsed_min:.1f}min", flush=True)
            log_f.write(f"{step},{loss_ema:.4f},{lr:.3e},{kt_ema or 0:.2f},{tokens_seen},{vram:.2f},{elapsed_min:.2f}\n")
            log_f.flush()
            if wb:
                wb.log({"loss": loss_ema, "lr": lr, "kt/s": kt_ema or 0,
                        "Mtokens": tokens_seen / 1e6, "vram_gb": vram}, step=step)

        if not cfg["smoke"] and (time.time() - t_last_ckpt) / 60 > cfg["ckpt_every_min"]:
            save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=cfg["keep_prev"])
            t_last_ckpt = time.time()

    if not cfg["smoke"]:
        save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=cfg["keep_prev"])
        atomic_save(model.state_dict(), os.path.join(out_dir, "sow-math2-final.pth"))
    log_f.close()

    total_min = (time.time() - t_start) / 60
    print(f"[done] steps={step} tokens={tokens_seen:,} elapsed={total_min:.1f}min avg={kt_ema or 0:.2f}kt/s")
    if first_loss is not None:
        vram = torch.cuda.max_memory_allocated() / 1e9
        ok = loss_ema is not None and loss_ema < first_loss - 0.5
        print(f"[smoke] first_loss={first_loss:.3f} last_ema={loss_ema:.3f} kt/s={kt_ema or 0:.2f} vram={vram:.1f}GB")
        print(f"[smoke] LOSS DECREASING: {'OK' if ok else 'FAIL'}")
        print(f"[smoke] planner predicted {pred_peak:.2f}GB vs measured {vram:.2f}GB "
              f"(delta {vram - pred_peak:+.2f}GB)")
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
