########################################################################################################
# sow-math v3 -- PyTorch reference for the mechanism used by ../sow-math-c/.
#
# Same model math as v1 (verbatim), same CUDA WKV kernel, same data -- the only
# change is HOW THE WEIGHTS ARE STORED AND UPDATED:
#
#   v1  fp32 master + fp32 AdamW         16 B/param   ceiling ~830M
#   v2  fp32 master + Adafactor factored  8 B/param   ceiling ~1.32B   (EXPERIMENTS.md E5)
#   v3  INT8 master + b1.58 ternary fwd + Adafactor + stochastic rounding
#                                         ~1.1 B/param for the six ternarised
#                                         backbone matrices  (92% of the params)
#
# The point of v3 is to be the cheap-to-iterate reference for sow-math-c: if the
# recipe (int8 master, ternary forward, factored 2nd moment, SR write-back) cannot
# learn in PyTorch at a few billion params, there is no reason to write 6000 lines
# of C for it. Everything below the storage layer is unchanged, so a v3 run is
# directly comparable to a v2 run on the same shape.
#
# What v3 canNOT do that sow-math-c can: autograd still materialises a fp32
# gradient for the params it owns, and emb/head stay full-precision Parameters, so
# the real ceiling here is a few billion params, not 13B. sow-math-c reaches 13B by
# never storing a gradient at all (layer-wise backward + immediate update).
# See README "v3 vs sow-math-c".
#
# --- original v1 header, still accurate for the unmodified parts ---
# Standalone DENSE fp32 sow-math trainer for Kaggle P100 / any sm_60+ GPU
#
# Dense fp32 arithmetic LM on ADD_base_8M (every (a,b) pair in [-999,999] for + and -).
# The default is the proven L12/D768/V65536 model = 191,084,544 params.
#
# What the 16GB fp32 ceiling actually is — see README "Model size tối đa cho 16GB fp32":
#   AdamW in fp32 keeps 16 B/param (weight 4 + grad 4 + exp_avg 4 + exp_avg_sq 4), so the parameter
#   count is capped near (budget - 1.74GB)/16 ≈ 830M REGARDLESS OF SHAPE; shape only decides how much
#   of the remainder activations eat and how long an epoch takes. Only grad_cp=True reaches the cap
#   (recompute makes the activation term 33.8x cheaper); the best non-degenerate fit is ~795M.
#   But ~800M costs ~30h/epoch = 4 Kaggle sessions — a whole week's 30h quota — and this task is
#   already solved at 191M (100% in-range). So the default deliberately stays small, and plan=True
#   prints the full shape/VRAM/epoch-time trade-off so the headroom stays visible either way.
#   The planner is a least-squares fit of 6 real P100 training steps, reproduces all of them within
#   0.12GB, and puts this default at 14.94GB against the 14.82GB that was actually measured.
#
# - Pure fp32 (P100 is sm_60: no bf16, and fp16 buys nothing without tensor cores)
# - fp32 CUDA WKV kernel embedded below; model math unchanged from the world-v3 trainer
# - Chunked cross-entropy over vocab 65536; optional gradient checkpointing per block (grad_cp)
# - Deterministic memmap sampler -> resume needs only global_step
# - Atomic checkpoints + wall-clock budget for Kaggle sessions. keep_prev is on because a 191M
#   checkpoint is 2.3GB; at the ~800M ceiling one checkpoint is 12.7GB and keep_prev must go False
#   to stay under Kaggle's ~20GB /kaggle/working limit.
#
# On Kaggle this runs as a script kernel with NO argv: edit the CFG block
# (the push helper rewrites it). Locally you can override via CLI args.
########################################################################################################

# ==== CFG (rewritten by scripts/push_kernel.py — keep one assignment per line) ====
CFG = dict(
    smoke=True,              # True: short throughput/loss check, False: full run
    smoke_steps=200,
    data_file="",            # "" = auto-discover (/kaggle/input/*/*.bin or ./data_pkg/*.bin)
    ctx_len=2048,            # v3 is the long-ctx path: grad_cp is mandatory, B stays 1
    micro_bsz=1,             # activation memory is linear in micro_bsz
    grad_accum=1,            # FIXED AT 1: the int8 masters step inside backward, so there is
                             # nowhere to accumulate dw across micro-batches. Raise ctx_len
                             # instead -- effective batch IS micro_bsz * ctx_len. sow-math-c
                             # has the same constraint for the same reason.
    n_layer=32,              # D3072/L32 = 4.15B. v2 (8 B/param) topped out at 1.32B on 16GB;
    n_embd=3072,             # v3's int8 backbone master is what lifts that ceiling.
    vocab_size=65536,
    head_size=64,            # the CUDA kernel is compiled with _C_=64 -- do not change
    # ---- v3 storage layer ----
    bitnet=True,             # b1.58 ternary forward on the 6 backbone matrices
    store_int8=True,         # int8 master (~1 B/param) instead of fp32 (4 B/param)
    sr_writeback=True,       # stochastic rounding back into the int8 master, so that
                             # updates smaller than one int8 step are not silently lost
    ternary_emb_head=False,  # reference keeps emb/head full precision -- keep it that way
    linear_dtype="fp16",     # "fp16" | "fp32". fp16 runs the backbone GEMMs on tensor
                             # cores (T4: 65 TFLOPS vs 8.1 fp32) and halves both the
                             # ternary code buffer and dw. The weights are 1.58-bit
                             # anyway, so fp16 is nowhere near the precision bottleneck;
                             # fp32 is kept as an option for an exact A/B.
    amp=True,                # run the BLOCK GRAPH in fp16, not just the weight operands.
                             # linear_dtype alone only touches ~20% of the step (the
                             # matmuls); the other 40% is elementwise traffic over fp32
                             # activations, so fp16 had to reach the activations to pay.
    # ---- optimiser ----
    optimizer="adafactor",   # "adafactor" | "adamw" (adamw kept for A/B only)
    lr_init=2e-4,            # NOT v1's 6e-4: EXPERIMENTS.md E6 measured divergence at 6e-4
    lr_final=2e-5,           # on a 1.32B Adafactor run, and this default is 3x bigger.
    warmup_steps=20,
    beta1=0.9,
    beta2=0.99,
    adam_eps=1e-18,
    adafactor_beta1=0.0,     # 0.0 keeps the optimiser state factored (row+col) -> ~0 B/param.
                             # Any first moment is a full rxc buffer and defeats the point.
    adafactor_eps=1e-30,
    adafactor_clip=1.0,      # per-tensor update-RMS clip, from the Adafactor paper
    adafactor_decay=-0.8,    # cumulative decay exponent: beta2_t = 1 - step^-0.8
    weight_decay=0.1,
    grad_clip=1.0,           # NOTE: with per-layer immediate updates a GLOBAL grad-norm clip
                             # is not computable. Adafactor's own RMS clip is what applies;
                             # this value only gates the per-tensor fallback.
    grad_cp=True,
    muon_lr=0.02,
    muon_momentum=0.95,
    ns_steps=5,
    exit_tokens=0,           # 0 = constant lr after warmup; else TOTAL multi-session budget
    time_budget_min=25,
    ckpt_every_min=30,
    keep_prev=False,
    ce_chunk=2048,           # logits chunk = ce_chunk x vocab x 4B
    seed=42,
    out_dir="",              # "" = /kaggle/working if present else ./out3
    resume="none",
    wandb_key="",            # WANDB_API_KEY; falls back to the env var. "" = no wandb
    wandb_project="sow-math-p100",
    wandb_run_name="",
    bench_shapes="",         # e.g. "2048x20,3072x32" -> sweep n_embd x n_layer, then exit
    bench_optim="adafactor",
    bench_ctx=2048,
    bench_micro_bsz=1,
    bench_grad_cp=True,
    bench_steps=10,
    plan=True,               # True: print the shape/VRAM table, then exit (no GPU needed)
    vram_budget_gb=15.0,
)
# ==== END CFG ====

import os, sys, math, time, glob, json, signal, argparse, hashlib, subprocess, gc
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
    in_dtype = q.dtype
    # The kernel is compiled with bf=float, so its operands must be fp32 -- it has
    # no fp16 code path. Under AMP the ambient dtype is fp16, so narrow to fp32
    # here and widen back, instead of handing the kernel a dtype it cannot take.
    q, w, k, v, a, b = [i.float().view(B, T, HC // head_size, head_size)
                        for i in [q, w, k, v, a, b]]
    y = SowRecurrence.apply(w, q, k, v, a, b).view(B, T, HC)
    return y if in_dtype == torch.float32 else y.to(in_dtype)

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
            self.receptance = SowInt8Linear(C, C, bias=False)
            self.key = SowInt8Linear(C, C, bias=False)
            self.value = SowInt8Linear(C, C, bias=False)
            self.output = SowInt8Linear(C, C, bias=False)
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

        self.key = SowInt8Linear(args.n_embd, args.n_embd * 4, bias=False)
        self.value = SowInt8Linear(args.n_embd * 4, args.n_embd, bias=False)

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
        self.blocks = nn.ModuleList()
        for i in range(args.n_layer):
            blk = Block(args, i)
            self.blocks.append(blk)
            # v3 hook: init + int8-convert this block immediately, so the fp32
            # weights of all n_layer blocks never coexist. Without it the fp32
            # model -- 4 bytes/param -- would have to be built in full before any
            # of it could be quantised, which is exactly what does not fit.
            if _BLOCK_HOOK is not None:
                _BLOCK_HOOK(self, i, blk)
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
# v3 storage layer: int8 master + b1.58 ternary forward + factored Adafactor + stochastic rounding
#
# Footprint of one ternarised matrix, rows x cols, with the default settings:
#     weights      int8 q                 rows*cols        (1 B/param)
#     scales       fp32 per row           rows*4
#     optimiser    Adafactor row+col      (rows+cols)*4     <- ~0 compared to AdamW's 8 B/param
# and nothing else. No fp32 master, no fp32 .grad, no full-size update scratch:
# the update runs in row chunks so the transient stays flat for any shape.
########################################################################################################

_BLOCK_HOOK = None      # set by build_model_v3(); called from SowModel.__init__ once per block


def quantize_rows_i8(w):
    """w[rows, cols] -> (int8 q, fp32 scale[rows]) with w[r,c] ~= q[r,c]*scale[r].

    Per-ROW, not per-tensor: a dtype-level quantiser needs one scale over the
    whole matrix, but these matrices have rows on very different magnitudes
    (the zero-initialised output/value rows are all-zero, and `att.w0`-style
    rows are not), so a single scale would throw away most of the 8 bits."""
    wf = w.detach().float()
    scale = wf.abs().amax(dim=1).clamp_min(1e-30) / 127.0
    q = (wf / scale.unsqueeze(1)).round_().clamp_(-127, 127).to(torch.int8)
    return q, scale


def stochastic_round_i8(x):
    """Unbiased round-to-int8.

    This is the piece that makes an int8 master trainable at all. Deterministic
    rounding destroys it: as soon as |lr * update| falls below half an int8 step,
    round() maps every element back onto the value it already had, learning stops,
    and the loss curve keeps looking perfectly healthy while it happens. Adding
    uniform(-0.5, 0.5) first gives E[round(x + eps)] == x, so sub-step updates
    survive as a random walk. sow-ternary/README.md documents the same trap
    ("update nhỏ hơn 1 LSB biến mất khi round") and solves it by refusing to
    quantise the master; v3 solves it by rounding stochastically."""
    y = x.add_(torch.rand_like(x).sub_(0.5))
    return y.round_().clamp_(-127, 127).to(torch.int8)


class Int8Master:
    """Training state for one ternarised matrix. Holds the int8 master, its row
    scales and Adafactor's factored second moment -- and a method that consumes a
    gradient immediately instead of letting it accumulate."""

    def __init__(self, w_fp32, name, cfg):
        self.name = name
        self.rows, self.cols = w_fp32.shape
        self.store_int8 = bool(cfg["store_int8"])
        self.sr = bool(cfg["sr_writeback"])
        self.bitnet = bool(cfg["bitnet"])
        self.f16 = str(cfg.get("linear_dtype", "fp16")).lower() == "fp16"
        self.wd = float(cfg["weight_decay"])
        self.eps = float(cfg["adafactor_eps"])
        self.clip = float(cfg["adafactor_clip"])
        self.decay = float(cfg["adafactor_decay"])
        self.lr = 0.0
        self.lr_scale = 1.0
        self.step = 0
        dev = w_fp32.device
        if self.store_int8:
            self.q, self.scale = quantize_rows_i8(w_fp32)
        else:
            # fp32 master: exactly v2's storage, kept so the two can be A/B'd.
            self.q = w_fp32.detach().float().clone()
            self.scale = None
        del w_fp32
        self.sq_row = torch.zeros(self.rows, dtype=torch.float32, device=dev)
        self.sq_col = torch.zeros(self.cols, dtype=torch.float32, device=dev)

    # ---- storage accounting -------------------------------------------------
    def bytes(self):
        n = self.rows * self.cols
        wb = n if self.store_int8 else n * 4
        sb = self.rows * 4 if self.store_int8 else 0
        return wb + sb + (self.rows + self.cols) * 4

    def state_dict(self):
        # No .cpu() here on purpose: torch.save moves one tensor at a time, while
        # a forced .cpu() would need a second full copy of the backbone in host RAM.
        d = {"step": self.step, "sq_row": self.sq_row, "sq_col": self.sq_col,
             "store_int8": self.store_int8}
        d["q"] = self.q
        if self.store_int8:
            d["scale"] = self.scale
        return d

    def load_state_dict(self, d):
        self.step = int(d["step"])
        self.sq_row.copy_(d["sq_row"].to(self.sq_row.device))
        self.sq_col.copy_(d["sq_col"].to(self.sq_col.device))
        if self.store_int8:
            self.q.copy_(d["q"].to(self.q.device))
            self.scale.copy_(d["scale"].to(self.scale.device))
        else:
            self.q.copy_(d["q"].to(self.q.device))

    # ---- forward ------------------------------------------------------------
    def _base_fp32(self):
        """A FRESH fp32 tensor, always. effective_weight_fp32() rounds and rescales
        in place, so returning the master itself would overwrite it with the
        ternary codes -- and the backward pass, which recomputes the weight, would
        then use a different matrix than the forward. (That is not hypothetical:
        it is what the storage test caught, as a dx mismatch of the same size as
        dx itself.)"""
        if self.store_int8:
            return self.q.to(torch.float32) * self.scale.unsqueeze(1)
        return self.q.detach().float().clone()

    def ternary_scale(self):
        """s = 1/mean(|W|) -- the b1.58 scale, from the int8 master directly.

        Note the direction: the CODES are round(w*s), and the dequantised weight
        is code/s = code*mean(|W|). Getting this backwards makes every code round
        to zero, which leaves the model a pure residual network that still trains
        (and still shows a falling loss), so ternary_stats_v3 exists to catch it."""
        if self.store_int8:
            rowabs = self.q.abs().sum(dim=1, dtype=torch.float32)
            mean_abs = (rowabs * self.scale).sum() / (self.rows * self.cols)
        else:
            mean_abs = self.q.abs().mean()
        return float(1.0 / mean_abs.clamp_min(1e-5))

    def effective_weight_fp32(self):
        """The weight the forward actually multiplies by: b1.58 ternary when
        bitnet is on, the plain dequantised master otherwise. Never keeps both a
        full fp32 master and a full fp32 copy alive at the same time."""
        base = self._base_fp32()
        if not self.bitnet:
            return base
        s = self.ternary_scale()
        code = base.mul_(s).round_().clamp_(-1.0, 1.0)
        return code.mul_(1.0 / s)

    def codes(self, f16=True):
        """The weight the GEMM actually needs: ternary codes, plus the per-tensor
        1/s for the caller to fold into the GEMM epilogue.

        Two things matter here, both learned the hard way:

        1. The ROUNDING DECISION is made in fp32 even when the output is fp16.
           Rounding the scale factor to fp16 first perturbs `q*scale*s` by ~5e-4,
           which is enough to push ~0.2% of the codes across a round() boundary --
           a measurably different quantisation of the same master, not just a
           rounding difference. The codes themselves are exactly {-1,0,1}, so
           narrowing the RESULT to fp16 costs nothing.
        2. It runs in row chunks off a fresh buffer, so no full-fp32 copy of the
           matrix ever exists, and mutating the scratch can never reach the master
           (asking for fp32 from an fp32 master returns the master itself).

        Folding 1/s into the epilogue is what removes the third full-size pass the
        original path spent on rescaling.
        """
        dt = torch.float16 if f16 else torch.float32
        out = torch.empty(self.rows, self.cols, dtype=dt, device=self.q.device)
        s = self.ternary_scale() if self.bitnet else 1.0
        # 256 MB chunks, not 8: profiled at 1.32B this is called three times per
        # matrix per step (forward, the grad_cp recompute, and the backward), and
        # fine chunking multiplied the ~5 kernels per chunk into ~10,000 launches
        # a step -- 40% of all CUDA time. Most matrices now fit in one chunk.
        for a, b in self._chunks(256 << 20):
            g = torch.empty(b - a, self.cols, dtype=torch.float32, device=self.q.device)
            g.copy_(self.q[a:b])
            if self.store_int8:
                g.mul_(self.scale[a:b].unsqueeze(1))
            if self.bitnet:
                g.mul_(s).round_().clamp_(-1.0, 1.0)
            out[a:b].copy_(g)
            del g
        return out, (1.0 / s if self.bitnet else 1.0)

    # ---- update -------------------------------------------------------------
    def _chunks(self, target_bytes=64 << 20):
        """Row chunks sized to bound the fp32 scratch. 64 MB default (not 8): this
        runs once per matrix per step and fine chunking multiplied the kernel
        count without reducing peak memory in any way that mattered."""
        per = max(1, int(target_bytes // max(1, self.cols * 4)))
        for s in range(0, self.rows, per):
            yield s, min(s + per, self.rows)

    @torch.no_grad()
    def apply_update(self, grad):
        """Adafactor on this matrix, then write the int8 master back.

        Three row-chunked passes over `grad` (second moment, then the RMS of the
        un-clipped update, then the update itself) so that neither the update
        vector nor the fp32 weight ever exists in full. `grad` is released by the
        caller right after this returns."""
        if grad is None:
            return
        if self.lr == 0.0:
            return
        self.step += 1
        beta2t = 1.0 - self.step ** self.decay

        tot = 0.0
        for s, e in self._chunks():
            g = grad[s:e].float()
            g2 = g.pow_(2)
            self.sq_row[s:e].mul_(1 - beta2t).add_(g2.mean(dim=-1), alpha=beta2t)
            self.sq_col.mul_(1 - beta2t).add_(g2.mean(dim=0), alpha=beta2t)
            del g2, g

        a = (self.sq_row.sum() / (self.sq_row + self.eps)).sqrt()      # [rows]
        b = (self.sq_col + self.eps).rsqrt()                          # [cols]
        with torch.no_grad():
            b2 = b * b
            acc = torch.zeros((), dtype=torch.float32, device=grad.device)
            for s, e in self._chunks():
                g2 = grad[s:e].float().pow_(2)
                g2.mul_(b2)
                acc = acc + (g2.sum(dim=1) * (a[s:e] * a[s:e])).sum()
                del g2
            rms = math.sqrt(max(float(acc) / (self.rows * self.cols), 0.0))
        inv_clip = 1.0 / max(1.0, rms / self.clip)

        lr = self.lr * self.lr_scale
        for s, e in self._chunks():
            u = grad[s:e].float()
            u.mul_(a[s:e].unsqueeze(1)).mul_(b.unsqueeze(0)).mul_(inv_clip)
            if self.store_int8:
                w = self.q[s:e].to(torch.float32)
                w.mul_(self.scale[s:e].unsqueeze(1))
                w.mul_(1.0 - lr * self.wd)
                w.add_(u, alpha=-lr)
                new_scale = w.abs().amax(dim=1).clamp_min(1e-30) / 127.0
                w.div_(new_scale.unsqueeze(1))
                self.q[s:e] = (stochastic_round_i8(w) if self.sr
                               else w.round_().clamp_(-127, 127).to(torch.int8))
                self.scale[s:e] = new_scale
                del w
            else:
                self.q[s:e].mul_(1.0 - lr * self.wd).add_(u, alpha=-lr)
            del u


class _Int8TernaryLinear(torch.autograd.Function):
    """y = x @ ternary(dequant(q, scale))^T, with the optimiser applied INSIDE
    the backward.

    Returning dx and nothing else is the entire trick. If dw were handed back as
    a gradient for a Parameter, autograd would hold a fp32 rows*cols buffer for
    the lifetime of the graph -- 4 B/param across the whole model -- and the int8
    master would have bought precisely nothing. Here dw goes straight into the
    master, which folds it into the factored state and rewrites the int8 master;
    the buffer then dies.

    Consequence worth stating plainly: gradient accumulation is impossible this
    way (there is nowhere to accumulate dw across micro-batches), so the
    effective batch IS micro_bsz * ctx_len. Raise ctx_len to raise the batch.
    sow-math-c has the identical constraint for the identical reason."""

    @staticmethod
    def forward(ctx, x, master, apply_grad):
        code, inv_s = master.codes(master.f16)
        if master.f16:
            # x stays fp32 in the graph; only the GEMM operand is narrowed, and the
            # saved copy is the narrowed one so dw costs half the memory.
            xh = x.half()
            ctx.save_for_backward(xh)
            y = (xh @ code.t()).float().mul_(inv_s)
        else:
            xf = x.float()
            ctx.save_for_backward(xf)
            y = (xf @ code.t()) * inv_s
        del code
        ctx.master = master
        ctx.apply_grad = apply_grad
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        m = ctx.master
        code, inv_s = m.codes(m.f16)           # recomputed: never saved, never grown
        if m.f16:
            dx = (dy.half() @ code).float().mul_(inv_s)
            if ctx.apply_grad:
                dw = (dy.half().reshape(-1, dy.shape[-1]).t()
                      @ x.reshape(-1, x.shape[-1])).float()
        else:
            dx = (dy.float() @ code) * inv_s
            if ctx.apply_grad:
                dw = dy.reshape(-1, dy.shape[-1]).float().t() @ x.reshape(-1, x.shape[-1])
        del code
        if ctx.apply_grad:
            m.apply_update(dw)
            del dw
        return dx, None, None


class SowInt8Linear(nn.Linear):
    """nn.Linear that can swap its weight for an int8 master after init.

    Subclasses nn.Linear on purpose: every line of the reference init code
    (`self.receptance.weight.data.uniform_(...)`, `nn.init.orthogonal_`,
    `weight.zero_()`) keeps working untouched, so the model math cannot drift
    while the storage changes underneath it."""

    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.master = None

    def convert(self, cfg, name):
        w = self.weight.detach()
        self.master = Int8Master(w, name, cfg)
        self.register_parameter("weight", None)   # drop the fp32 Parameter

    def forward(self, x):
        if self.master is None:
            return super().forward(x)
        return _Int8TernaryLinear.apply(x, self.master, True)


def iter_masters(model):
    for i, blk in enumerate(model.blocks):
        for nm in ("receptance", "key", "value", "output"):
            yield getattr(blk.att, nm)
        for nm in ("key", "value"):
            yield getattr(blk.ffn, nm)


def masters_bytes(model):
    return sum(l.master.bytes() for l in iter_masters(model) if l.master is not None)


def model_bytes_breakdown(model, cfg):
    """What actually sits on the card, by category -- the number the planner is
    calibrated against."""
    per = max(1, cfg["n_layer"])
    n_backbone = 0
    for l in iter_masters(model):
        if l.master is not None:
            n_backbone += l.master.rows * l.master.cols
    return {"backbone_int8_params": n_backbone, "masters_bytes": masters_bytes(model)}


########################################################################################################
# Adafactor (math verbatim from sow_math_train2.py) -- drives the fp32 params that are
# NOT ternarised: emb, head, the four LoRA pairs and every norm/vector.
########################################################################################################

_ADAF_SCRATCH = {"t": None}


def _ada_scratch(shape, device):
    """One reusable full-size fp32 scratch. The factored update never needs to
    materialise the (r,c) second moment: up_ij = grad_ij * sqrt(sum(row)/row_i) / sqrt(col_j),
    so a single buffer holds grad^2 and is then overwritten with the update."""
    t = _ADAF_SCRATCH["t"]
    if t is None or t.shape != torch.Size(shape) or t.device != device:
        t = torch.empty(shape, dtype=torch.float32, device=device)
        _ADAF_SCRATCH["t"] = t
    return t


class Adafactor(torch.optim.Optimizer):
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
                grad = g.float()
                if b1 is not None:
                    m = st["exp_avg"]
                    m.lerp_(grad, 1 - b1)
                    grad = m
                beta2t = 1.0 - st["step"] ** dr
                upd = _ada_scratch(grad.shape, grad.device)
                if factored:
                    row, col = st["sq_row"], st["sq_col"]
                    torch.mul(grad, grad, out=upd)
                    row.mul_(1 - beta2t).add_(beta2t * upd.mean(dim=-1))
                    col.mul_(1 - beta2t).add_(beta2t * upd.mean(dim=-2))
                    a = (row.sum() / (row + eps)).sqrt()
                    b = (col + eps).rsqrt()
                    torch.mul(grad, a.unsqueeze(-1), out=upd)
                    upd.mul_(b.unsqueeze(-2))
                else:
                    v = st["sq"]
                    v.mul_(1 - beta2t).add_(beta2t * grad.pow(2))
                    torch.mul(grad, (v + eps).rsqrt(), out=upd)
                upd.div_(torch.clamp(upd.norm() / math.sqrt(upd.numel()) / clip, min=1.0))
                if wd > 0:
                    p.mul_(1 - lr * wd)
                p.add_(upd, alpha=-lr)


########################################################################################################
# Build / optimiser / lr plumbing for v3
########################################################################################################

def _v3_init_block(block, i, args, cfg, dev):
    """apply_init_weight()'s per-block rules, then immediately quantise the six
    matrices. Doing it here (rather than after the whole model exists) is what
    keeps peak memory flat: only ONE block's fp32 weights are ever alive."""
    with torch.no_grad():
        for lin, gain in ((block.att.receptance, 1.0), (block.att.key, 0.1),
                          (block.att.value, 1.0), (block.ffn.key, 1.0)):
            lin.weight.data = lin.weight.data.to(dev)
            nn.init.orthogonal_(lin.weight, gain=gain)
        for lin in (block.att.output, block.ffn.value):
            lin.weight.data = lin.weight.data.to(dev)
            lin.weight.zero_()
        for p in block.parameters():
            if p.device.type != dev:
                p.data = p.data.to(dev)
        block.att.ln_x.weight.fill_(((1 + i) / args.n_layer) ** 0.7)

    for lin, nm in ((block.att.receptance, "att.receptance"), (block.att.key, "att.key"),
                    (block.att.value, "att.value"), (block.att.output, "att.output"),
                    (block.ffn.key, "ffn.key"), (block.ffn.value, "ffn.value")):
        lin.convert(cfg, "blocks.%d.%s.weight" % (i, nm))
    if (i + 1) % 8 == 0 or i == args.n_layer - 1:
        print("[init] block %d/%d quantised, cuda %.2f GB" %
              (i + 1, args.n_layer, torch.cuda.memory_allocated() / 1e9), flush=True)


def build_model_v3(cfg):
    global _BLOCK_HOOK
    from types import SimpleNamespace
    margs = SimpleNamespace(n_layer=cfg["n_layer"], n_embd=cfg["n_embd"],
                            vocab_size=cfg["vocab_size"], head_size=cfg["head_size"],
                            dim_att=cfg["n_embd"])
    dev = "cuda"
    _BLOCK_HOOK = lambda model, i, blk: _v3_init_block(blk, i, margs, cfg, dev)
    try:
        model = SowModel(margs)
    finally:
        _BLOCK_HOOK = None
    model = model.to(dev)
    with torch.no_grad():
        nn.init.uniform_(model.emb.weight, a=-1e-4, b=1e-4)
        gain = (0.5 * math.sqrt(margs.vocab_size / margs.n_embd)
                if margs.vocab_size > margs.n_embd else 0.5)
        nn.init.orthogonal_(model.head.weight, gain=gain)
    return model


def build_optimizer_v3(model, cfg):
    """Adafactor over the fp32 remainder only. The int8 masters are not in
    model.parameters() at all -- they own their own update."""
    lr_decay, lr_1x, lr_2x = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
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
    groups = [g for g in groups if g["params"]]
    print("[opt] adafactor(fp32 remainder): 1x=%s 2x=%s decay=%s | masters=%s int8 matrices" % (
        format(sum(p.numel() for p in lr_1x), ","),
        format(sum(p.numel() for p in lr_2x), ","),
        format(sum(p.numel() for p in lr_decay), ","),
        format(sum(1 for _ in iter_masters(model)))))
    return Adafactor(groups, lr=cfg["lr_init"], eps=cfg["adafactor_eps"],
                     clip_threshold=cfg["adafactor_clip"], decay_rate=cfg["adafactor_decay"],
                     beta1=cfg["adafactor_beta1"], weight_decay=0.0)


def set_lr_v3(model, opt, cfg, lr):
    for g in opt.param_groups:
        g["lr"] = lr * g["my_lr_scale"]
    for l in iter_masters(model):
        if l.master is not None:
            l.master.lr = lr


def masters_state_dict(model):
    out = {}
    for l in iter_masters(model):
        if l.master is not None:
            out[l.master.name] = l.master.state_dict()
    return out


def masters_load_state_dict(model, sd, strict=True):
    n = 0
    for l in iter_masters(model):
        if l.master is None:
            continue
        key = l.master.name
        if key in sd:
            l.master.load_state_dict(sd[key])
            n += 1
        elif strict:
            sys.exit("[resume] FATAL: no int8 master state for %s" % key)
    return n


########################################################################################################
# v3 VRAM planner -- shape aware, because "bytes/param" alone no longer describes this
########################################################################################################

V3_MISC_GB = 1.00          # CUDA context + cuBLAS/cuDNN workspaces + allocator fragmentation


def v3_backbone_bytes(n_layer, n_embd):
    """Exactly what Int8Master.bytes() adds up to over the 6 ternarised matrices.

    12*C^2 because the six are 4 x [C,C], [4C,C] and [C,4C] = 4C^2 + 4C^2 + 4C^2.
    Scales are per row: C+C+C+C+4C+C = 9C fp32 per layer."""
    C = n_embd
    per_layer = 12 * C * C
    return n_layer * per_layer + n_layer * 9 * C * 4


def v3_predict_peak_gb(cfg, ctx_len=None, micro_bsz=None):
    C, L, V = cfg["n_embd"], cfg["n_layer"], cfg["vocab_size"]
    ctx_len = cfg["ctx_len"] if ctx_len is None else ctx_len
    micro_bsz = cfg["micro_bsz"] if micro_bsz is None else micro_bsz

    backbone = v3_backbone_bytes(L, C) if cfg["store_int8"] else 4 * (L * 12 * C * C)

    # fp32 params that still go through autograd: weight + fp32 .grad each
    d_decay, d_aaa, d_mv, d_gate = lora_dims(C)
    other = L * (19 * C + 2 * C * (d_decay + d_aaa + d_mv + d_gate)) + 4 * C
    vocab_side = 2 * V * C
    fp32_params = 8.0 * (other + vocab_side) / 1e9

    # grad_cp keeps one block input per layer; fp32 in this trainer
    stash = L * micro_bsz * ctx_len * C * 4.0 / 1e9
    # logits + dlogits + the softmax scratch, chunked over rows
    ce = 3.0 * cfg["ce_chunk"] * V * 4.0 / 1e9
    # the biggest matrix as fp16: dw + the ternary code buffer (~2 copies)
    trans = 2.0 * 2.0 * (4.0 * C * C) / 1e9

    return backbone / 1e9 + fp32_params + stash + ce + trans + V3_MISC_GB


def v3_n_params(cfg):
    C, L, V = cfg["n_embd"], cfg["n_layer"], cfg["vocab_size"]
    d_decay, d_aaa, d_mv, d_gate = lora_dims(C)
    per_layer = 12 * C * C + 19 * C + 2 * C * (d_decay + d_aaa + d_mv + d_gate)
    return L * per_layer + 2 * V * C + 4 * C


def print_plan_v3(cfg):
    budget = cfg["vram_budget_gb"]
    C, L, V = cfg["n_embd"], cfg["n_layer"], cfg["vocab_size"]
    P = v3_n_params(cfg)
    bb = v3_backbone_bytes(L, C)
    print("[plan] budget %.2fGB | ctx %d | micro_bsz %d | grad_cp %s | vocab %d"
          % (budget, cfg["ctx_len"], cfg["micro_bsz"], cfg["grad_cp"], V))
    print("[plan] storage: int8=%s ternary=%s sr=%s adafactor_beta1=%s"
          % (cfg["store_int8"], cfg["bitnet"], cfg["sr_writeback"], cfg["adafactor_beta1"]))
    bpp_backbone = bb / (L * 12 * C * C)
    print("[plan] backbone  %d x 12C^2 = %.2fB params at %.2f B/param -> %.2f GB"
          % (L, L * 12 * C * C / 1e9, bpp_backbone, bb / 1e9))
    print("[plan] remainder (emb+head+LoRA+norms) is fp32 weight + fp32 .grad = 8 B/param")
    print("[plan] params %.2fB | predicted peak %.2f GB (%.2f GiB) vs budget %.2f -> %s"
          % (P / 1e9, v3_predict_peak_gb(cfg), v3_predict_peak_gb(cfg) / 1.073741824,
             budget, "OK" if v3_predict_peak_gb(cfg) <= budget else "OVER"))
    print("[plan] --- depths at D%d, ctx %d, bsz %d ---" % (C, cfg["ctx_len"], cfg["micro_bsz"]))
    print("[plan] %8s %10s %9s %8s %6s" % ("n_layer", "params", "backbone", "peak", "fit"))
    for LL in range(max(2, L - 16), L + 33, 8):
        c2 = dict(cfg)
        c2["n_layer"] = LL
        pk = v3_predict_peak_gb(c2)
        print("[plan] %8d %9.2fB %8.2fG %7.2fG %6s%s"
              % (LL, v3_n_params(c2) / 1e9, v3_backbone_bytes(LL, C) / 1e9, pk,
                 "OK" if pk <= budget else "NO", "   <- default" if LL == L else ""))
    print("[plan] predictions only -- confirm with bench_shapes on the real card")




########################################################################################################
# Loss: chunked CE + L2Wrap-equivalent aux loss (0.5*1e-4*max_logit^2, same gradient as official L2Wrap)
########################################################################################################

def chunked_ce_loss(hidden, head_weight, targets, ce_chunk):
    BT = hidden.shape[0]
    total = hidden.new_zeros(())
    def chunk_loss(h, y):
        logits = F.linear(h, head_weight)
        fl = logits.float()
        ce = F.cross_entropy(fl, y, reduction="sum")
        # the L2Wrap term is computed on the widened logits so that turning AMP on
        # does not silently change this auxiliary loss (the reference is fp32)
        l2 = 0.5e-4 * (fl.max(dim=-1).values ** 2).sum()
        return ce + l2
    for s in range(0, BT, ce_chunk):
        e = min(s + ce_chunk, BT)
        total = total + ckpt_fn(chunk_loss, hidden[s:e], targets[s:e], use_reentrant=False)
    return total / BT


########################################################################################################
# Optimizer + LR schedule (port of src/model.py configure_optimizers + src/trainer.py)
########################################################################################################

########################################################################################################
# Muon (ported from nil0x9/flash-muon) — single-GPU Newton-Schulz orthogonalised momentum.
#
# flash-muon's two transferable ideas, minus the distributed machinery it needs for multi-GPU:
#   1. one momentum buffer per 2D weight instead of AdamW's two fp32 moments -> 12 B/param not 16 B;
#   2. memory-light Newton-Schulz: the (n,n) Gram matrices and A@A go into cached, reused buffers, so
#      the inner loop does not allocate per step. P100 has no bf16 tensor cores, so NS runs in fp32
#      (bf16 would be emulated and slower) — the optimizer-state win is the point, not bf16.
########################################################################################################

_NS_BUFS = {}

def _ns_buf(slot, shape, dtype, device):
    key = (slot, shape, dtype, device)
    b = _NS_BUFS.get(key)
    if b is None:
        b = torch.empty(shape, dtype=dtype, device=device)
        _NS_BUFS[key] = b
    return b


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Orthogonalise a 2D matrix with the 5-term Newton-Schulz quintic iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = G.size(0) > G.size(1)
    X = G.mT if transposed else G
    X = X / (X.norm() + eps)
    r = X.size(0)
    A = _ns_buf(0, (r, r), X.dtype, X.device)
    A2 = _ns_buf(1, (r, r), X.dtype, X.device)
    for _ in range(steps):
        torch.mm(X, X.mT, out=A)          # A  = X X^T
        torch.mm(A, A, out=A2)            # A2 = A^2
        X = a * X + (b * A + c * A2) @ X  # X <- a X + (b A + c A^2) X
    return X.mT if transposed else X


class MuonSingle(torch.optim.Optimizer):
    """Muon for 2D hidden weights on one GPU (flash-muon muon.py with the all_gather loop dropped)."""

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
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp_(buf, group["momentum"]) if group["nesterov"] else buf
                if g.ndim == 4:
                    g = g.view(len(g), -1)
                g = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(g, alpha=-group["lr"] * max(1, p.size(-2) / p.size(-1)) ** 0.5)


class CompositeOptimizer:
    """Runs Muon on its param group and AdamW on the rest behind the plain optimiser API."""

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


def build_optimizer(model, cfg):
    use_muon = str(cfg.get("optimizer", "adamw")).lower() == "muon"
    lr_decay, lr_1x, lr_2x, muon = [], [], [], []
    for n, p in model.named_parameters():
        # Muon is for the 2D hidden weights only — never the embedding or the head (muon.py's own rule).
        if use_muon and p.ndim == 2 and n.endswith(".weight") and "emb." not in n and "head." not in n:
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
    print(f"[opt] {cfg.get('optimizer', 'adamw')}: 1x={sum(p.numel() for p in lr_1x):,} "
          f"2x={sum(p.numel() for p in lr_2x):,} decay={sum(p.numel() for p in lr_decay):,} "
          f"muon={sum(p.numel() for p in muon):,}")
    adam = torch.optim.AdamW(groups, lr=cfg["lr_init"], betas=(cfg["beta1"], cfg["beta2"]),
                             eps=cfg["adam_eps"], weight_decay=0.0, amsgrad=False)
    if not use_muon or not muon:
        return adam
    muon_opt = MuonSingle(
        [{"params": muon, "weight_decay": cfg["weight_decay"],
          "my_lr_scale": cfg["muon_lr"] / cfg["lr_init"]}],
        lr=cfg["muon_lr"], weight_decay=cfg["weight_decay"],
        momentum=cfg["muon_momentum"], nesterov=True, ns_steps=cfg["ns_steps"])
    return CompositeOptimizer([adam, muon_opt])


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


########################################################################################################
# Data
########################################################################################################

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


########################################################################################################
# fp32 VRAM budget planner — least-squares fit of 6 real P100 training steps
########################################################################################################
# Measured on a Tesla P100-PCIE-16GB at L12/D768/V65536, ctx512 (6 points, real forward + chunked CE
# + backward + clip + AdamW step):
#
#   grad_cp=False   peak(bsz) = 4.797 + 0.8450 * bsz  GB      (bsz 8/10/12 -> 11.44/13.48/14.82)
#   grad_cp=True    peak(bsz) = 4.720 + 0.0250 * bsz  GB      (bsz 8/10/12 ->  4.92/ 4.97/ 5.02)
#
# Subtracting the fp32 AdamW state (16 B x 191,084,544 = 3.057GB) from the intercepts leaves the same
# 1.74GB of batch-independent cost for both, and the slopes become the activation term:
#
#   peak = 1.74GB + 16*P/1e9 + alpha(grad_cp) * L*B*T*C
#   alpha(False) = 1.7908e-7 GB/unit    alpha(True) = 5.2982e-9 GB/unit     (33.8x cheaper)
#
# The 1.74GB is CUDA context + cuBLAS/cuDNN workspace + the CE logit chunk (ce_chunk x vocab x 4B =
# 512MB) + allocator fragmentation. All 6 points reproduce within 0.12GB.
#
# Throughput for the time column: 191.08M params x 145.48M tokens took 432.3min -> 6.45 TFLOPS, i.e.
# 69.4% of the P100's 9.3 TFLOPS fp32 peak. That 0.694 converts a parameter count into an epoch time.

PLANNER_OVERHEAD_GB = 1.74
PLANNER_ALPHA = {False: 1.7908e-7, True: 5.2982e-9}
P100_FP32_TFLOPS = 9.3e12
P100_EFFICIENCY = 0.694          # measured, not assumed
ADD8M_EPOCH_TOKENS = 145_479_034  # one epoch of ADD_base_8M


def lora_dims(n_embd):
    """The four D_*_LORA widths SowTimeMix picks for this n_embd."""
    root = math.sqrt(n_embd)
    def bucket(coef):
        return max(32, int(round(coef * root / 32)) * 32)
    return bucket(2.5), bucket(2.5), bucket(1.7), bucket(5)


def n_params(n_layer, n_embd, vocab_size):
    """Exact parameter count of SowModel at these dims (191,084,544 at L12/D768/V65536)."""
    d_decay, d_aaa, d_mv, d_gate = lora_dims(n_embd)
    per_layer = 12 * n_embd ** 2 + 19 * n_embd + 2 * n_embd * (d_decay + d_aaa + d_mv + d_gate)
    return n_layer * per_layer + 2 * vocab_size * n_embd + 4 * n_embd


def predict_peak_gb(n_layer, n_embd, vocab_size, ctx_len, micro_bsz, grad_cp):
    return (PLANNER_OVERHEAD_GB
            + 16 * n_params(n_layer, n_embd, vocab_size) / 1e9
            + PLANNER_ALPHA[bool(grad_cp)] * n_layer * micro_bsz * ctx_len * n_embd)


def epoch_hours(total_params, tokens):
    return 6 * total_params * tokens / (P100_FP32_TFLOPS * P100_EFFICIENCY) / 3600


def largest_shape(n_embd, vocab_size, ctx_len, micro_bsz, grad_cp, budget_gb):
    """Deepest n_layer whose predicted peak still fits the budget at this width."""
    n_layer = 1
    while predict_peak_gb(n_layer + 1, n_embd, vocab_size, ctx_len, micro_bsz, grad_cp) <= budget_gb:
        n_layer += 1
    return n_layer


def print_plan(cfg, tokens):
    """Enumerate shapes that fit the budget. Runs with no GPU and no data file."""
    budget = cfg["vram_budget_gb"]
    print(f"[plan] budget {budget:.2f}GB | ctx {cfg['ctx_len']} | micro_bsz {cfg['micro_bsz']} | "
          f"vocab {cfg['vocab_size']} | grad_cp {cfg['grad_cp']} | tokens/epoch {tokens:,}")
    print(f"[plan] fp32 AdamW costs 16B/param, so params are capped near "
          f"{(budget - PLANNER_OVERHEAD_GB) * 1e9 / 16 / 1e6:.0f}M no matter the shape; "
          f"the shape only spends the rest on activations")
    print(f"[plan] {'n_embd':>6} {'n_layer':>7} {'params':>10} {'static':>8} {'act':>6} "
          f"{'peak':>7} {'tokens/step':>11} {'h/epoch':>8} {'sessions':>9}")
    rows = []
    for grad_cp in (True, False):
        for n_embd in (512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1792, 2048, 2560, 3072):
            n_layer = largest_shape(n_embd, cfg["vocab_size"], cfg["ctx_len"],
                                    cfg["micro_bsz"], grad_cp, budget)
            if n_layer < 2:
                continue
            p = n_params(n_layer, n_embd, cfg["vocab_size"])
            peak = predict_peak_gb(n_layer, n_embd, cfg["vocab_size"], cfg["ctx_len"],
                                   cfg["micro_bsz"], grad_cp)
            h = epoch_hours(p, tokens)
            rows.append((grad_cp, n_embd, n_layer, p, peak, h))
            print(f"[plan] {n_embd:>6} {n_layer:>7} {p/1e6:>9.0f}M {16*p/1e9:>7.2f}G "
                  f"{peak - PLANNER_OVERHEAD_GB - 16*p/1e9:>5.2f}G {peak:>6.2f}G "
                  f"{cfg['ctx_len']*cfg['micro_bsz']:>11} {h:>7.1f}h {math.ceil(h/8):>9}")
    if rows:
        grad_cp, n_embd, n_layer, p, peak, h = max(rows, key=lambda r: r[3])
        print(f"[plan] max params: n_layer={n_layer} n_embd={n_embd} grad_cp={grad_cp} -> "
              f"{p:,} params, peak {peak:.2f}GB, {h:.1f}h/epoch ({math.ceil(h/8)} Kaggle sessions)")
    print("[plan] these are predictions — confirm with bench_bsz on the real card before a long run")


########################################################################################################
# Batch-size / grad_cp benchmark (bench_bsz="8,12,16") — where is the P100 memory-throughput
# optimum for THIS model? Runs the exact training step (forward + chunked CE + backward + clip +
# AdamW) at each point and reports kt/s, per-step ms and peak VRAM. Ascending order, peak-memory
# stats reset per point; an OOM stops that grad_cp row instead of killing the session.
# (ported verbatim from sow-ternary/train_ternary_p100.py)
########################################################################################################

def run_bench(cfg, model, sampler, wb=None):
    sizes = [int(s) for s in str(cfg["bench_bsz"]).split(",") if s.strip()]
    gcs = [s.strip() in ("1", "True", "true") for s in str(cfg["bench_grad_cp"]).split(",") if s.strip()]
    onames = [s.strip() for s in str(cfg["bench_optim"]).split(",") if s.strip()]
    warmup, timed = 5, cfg["bench_steps"]
    model.train()
    print(f"[bench] ctx_len={cfg['ctx_len']} sizes={sizes} grad_cp={gcs} optim={onames} "
          f"warmup={warmup} timed={timed}")
    results = []
    step_i = 0
    for oname in onames:
        for gc in gcs:
            for b in sizes:
                opt = build_optimizer(model, {**cfg, "optimizer": oname})
                sampler.micro_bsz = b
                tps = cfg["ctx_len"] * b
                opt.zero_grad(set_to_none=True)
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
                    print(f"[bench] {oname} grad_cp={int(gc)} micro_bsz={b}: OOM -> skipping larger sizes", flush=True)
                    # Drop the failed step's tensors before continuing: this frame still holds
                    # x/y/hidden/loss, and leaving them alive inflates the NEXT point's
                    # peak-memory reading (seen as a bogus 10.2GB reading right after an OOM).
                    x = y = hidden = loss = None
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    break
                vram = torch.cuda.max_memory_allocated() / 1e9
                kt = tps / dt / 1000
                results.append((oname, gc, b, tps, kt, dt * 1000, vram))
                print(f"[bench] {oname:5s} grad_cp={int(gc)} micro_bsz={b:3d} tokens/step={tps:6d} "
                      f"{kt:5.2f} kt/s step={dt*1000:7.1f}ms peak_vram={vram:5.2f}GB", flush=True)
                if wb:
                    wb.log({"bench/kt_s": kt, "bench/step_ms": dt * 1000, "bench/peak_vram_gb": vram,
                            "bench/tokens_per_step": tps, "bench/grad_cp": int(gc),
                            "bench/micro_bsz": b, "bench/optimizer": oname}, step=step_i)
                step_i += 1
                del opt
                torch.cuda.empty_cache()
    if results:
        print("[bench] ---- summary ----")
        for oname, gc, b, tps, kt, ms, vram in results:
            print(f"[bench] {oname:5s} grad_cp={int(gc)} micro_bsz={b:3d}: {kt:5.2f} kt/s, "
                  f"step {ms:7.1f}ms, peak {vram:5.2f}GB, {kt*1000*8*3600/1e6:.0f}M tok/8h session")
        if len(onames) > 1:
            by = {(o, gc, b): (kt, ms, vram) for o, gc, b, tps, kt, ms, vram in results}
            first = onames[0]
            for o in onames[1:]:
                for gc in gcs:
                    for b in sizes:
                        a, c = by.get((first, gc, b)), by.get((o, gc, b))
                        if a and c:
                            print(f"[bench] {o} vs {first} @grad_cp={int(gc)} bsz={b}: "
                                  f"{c[0]/a[0]-1:+.1%} kt/s, {c[1]/a[1]-1:+.1%} step time, "
                                  f"{c[2]-a[2]:+.2f}GB peak VRAM")


########################################################################################################
# Checkpointing
########################################################################################################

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
        "masters": masters_state_dict(model),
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


def init_wandb(cfg, tag=""):
    """Start a wandb run when a key is configured (CFG wandb_key, else the env var), else None.
    Installs wandb on demand — Kaggle images do not ship it."""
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


def ternary_stats_v3(model):
    """Health check on the forward quantiser. Same trap as the reference trainer's
    [ternary] print: if the ternary path is dead the model still trains, just at
    int8 resolution, and nothing in the loss curve would show it."""
    def frac(code):
        n = code.numel()
        return ((code == -1).sum().item() / n, (code == 0).sum().item() / n,
                (code == 1).sum().item() / n)

    print("[ternary] backbone code distribution (expect ~33/33/33; ~0% zero = dead quantiser)")
    L = model.args.n_layer
    for i in (0, L // 2, L - 1):
        for nm in ("key", "value"):
            m = getattr(model.blocks[i].att, nm).master
            if m is None:
                continue
            s = m.ternary_scale()
            with torch.no_grad():
                w = m._base_fp32()
                code = w.mul_(s).round_().clamp_(-1, 1).to(torch.int8)
                del w
            a, b, c = frac(code)
            print("[ternary]   blocks.%d.att.%s  -1=%.2f%% 0=%.2f%% +1=%.2f%% (scale %.6g)"
                  % (i, nm, a * 100, b * 100, c * 100, s))
            del code


def run_bench_v3(cfg, sampler, wb=None):
    """Shapes x ctx sweep. Each point runs the REAL training step (forward with
    grad_cp + chunked CE + backward, which is where the int8 update happens, +
    Adafactor) and reports throughput and peak VRAM, then exits."""
    shapes = []
    for tok in str(cfg["bench_shapes"]).split(","):
        tok = tok.strip()
        if tok:
            C, L = (int(v) for v in tok.lower().split("x"))
            shapes.append((C, L))
    warmup, timed = 3, cfg["bench_steps"]
    results = []
    print(f"[bench] v3 shapes={shapes} ctx={cfg['bench_ctx']} micro_bsz={cfg['bench_micro_bsz']} "
          f"grad_cp={cfg['bench_grad_cp']} warmup={warmup} timed={timed}", flush=True)
    for (C, L) in shapes:
        c2 = dict(cfg)
        c2["n_embd"], c2["n_layer"] = C, L
        c2["ctx_len"], c2["micro_bsz"] = cfg["bench_ctx"], cfg["bench_micro_bsz"]
        torch.cuda.empty_cache()
        gc.collect()
        try:
            model = build_model_v3(c2)
        except torch.cuda.OutOfMemoryError:
            print(f"[bench] D{C}/L{L}: OOM building model", flush=True)
            torch.cuda.empty_cache()
            gc.collect()
            continue
        opt = build_optimizer_v3(model, c2)
        sampler.micro_bsz = cfg["bench_micro_bsz"]
        sampler.ctx_len = cfg["bench_ctx"]
        tps = cfg["bench_ctx"] * cfg["bench_micro_bsz"]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = None
            x = y = hidden = loss = None
            for i in range(warmup + timed):
                x, y = sampler.get_batch(i, "cuda")
                set_lr_v3(model, opt, c2, c2["lr_init"])
                loss = forward_and_loss(model, x, y, c2, cfg["bench_grad_cp"])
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
            print(f"[bench] D{C}/L{L}: OOM at the step", flush=True)
            x = y = hidden = loss = None
            del model, opt
            torch.cuda.empty_cache()
            gc.collect()
            continue
        vram = torch.cuda.max_memory_allocated() / 1e9
        P = v3_n_params(c2)
        kt = tps / dt / 1000
        results.append((C, L, P, tps, kt, dt * 1000, vram))
        print(f"[bench] D{C}/L{L} {P/1e9:.2f}B tok/step={tps:5d} {kt:6.3f} kt/s "
              f"step={dt*1000:8.1f}ms peak_vram={vram:5.2f}GB", flush=True)
        if wb:
            wb.log({"bench/kt_s": kt, "bench/step_ms": dt * 1000, "bench/peak_vram_gb": vram,
                    "bench/params_B": P / 1e9, "bench/n_embd": C, "bench/n_layer": L},
                   step=len(results))
        x = y = hidden = loss = None
        del model, opt
        torch.cuda.empty_cache()
        gc.collect()
    if results:
        print("[bench] ---- summary ----")
        for C, L, P, tps, kt, ms, vram in results:
            print(f"[bench] D{C}/L{L} {P/1e9:.2f}B: {kt:6.3f} kt/s, {ms:8.1f}ms, {vram:5.2f}GB, "
                  f"{kt*1000*3600/1e6:.0f}M tok/h")


def amp_ctx(cfg):
    """Autocast for the whole block graph. LayerNorm/GroupNorm, softmax and the CE
    stay fp32 (autocast's own policy), so only the bulk elementwise traffic and the
    matmuls narrow -- which is exactly where the step's time goes."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=bool(cfg.get("amp", False)))


def forward_and_loss(model, x, y, cfg, grad_cp):
    with amp_ctx(cfg):
        hidden = model.forward_features(x, grad_cp=grad_cp)
        loss = chunked_ce_loss(hidden.view(-1, cfg["n_embd"]), model.head.weight,
                               y.reshape(-1), cfg["ce_chunk"])
    return loss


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
    ns = p.parse_args()
    cfg.update(vars(ns))

    assert cfg["ctx_len"] % CHUNK_LEN == 0
    assert cfg["head_size"] == 64, "kernel compiled with _C_=64"

    if cfg["plan"]:
        # pure arithmetic on the calibrated model: no GPU, no kernel build, no data file required
        tokens = ADD8M_EPOCH_TOKENS
        df = find_data_file(cfg)
        if df:
            tokens = os.path.getsize(df) // 2  # uint16 tokens
            print(f"[plan] token count read from {df}: {tokens:,}")
        print_plan_v3(cfg)
        return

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
                            head_size=cfg["head_size"], dim_att=cfg["n_embd"])
    model = build_model_v3(cfg)
    n_param_total = v3_n_params(cfg)
    pred_peak = v3_predict_peak_gb(cfg)
    print(f"[model] v3 L{cfg['n_layer']} D{cfg['n_embd']} V{cfg['vocab_size']} = {n_param_total:,} params "
          f"({n_param_total/1e9:.2f}B) | backbone int8 {v3_backbone_bytes(cfg['n_layer'], cfg['n_embd'])/1e9:.2f} GB "
          f"+ masters state {masters_bytes(model)/1e9:.2f} GB | planner peak {pred_peak:.2f}GB "
          f"vs budget {cfg['vram_budget_gb']:.2f}GB")
    if pred_peak > cfg["vram_budget_gb"]:
        print(f"[model] WARNING: predicted peak {pred_peak:.2f}GB is over vram_budget_gb="
              f"{cfg['vram_budget_gb']:.2f}GB — lower n_layer / ctx_len, or run plan=True")
    if cfg["bitnet"]:
        ternary_stats_v3(model)

    opt = build_optimizer_v3(model, cfg)

    data_file = find_data_file(cfg)
    if data_file is None and not cfg["smoke"]:
        sys.exit("[data] FATAL: full run requires a real data file (synthetic fallback is smoke-only)")
    sampler = Sampler(data_file, cfg["ctx_len"], cfg["micro_bsz"], cfg["seed"], cfg["vocab_size"])
    tokens_per_step = cfg["ctx_len"] * cfg["micro_bsz"]

    wi = "bench" if cfg["bench_shapes"] else ("smoke" if cfg["smoke"] else "train")
    wb = init_wandb(cfg, tag=f"{cfg['optimizer']}-{wi}")

    if cfg["bench_shapes"]:
        run_bench_v3(cfg, sampler, wb)
        if wb:
            wb.finish()
        return

    step, tokens_seen = 0, 0
    ck = find_resume_ckpt(cfg, out_dir)
    if ck:
        print(f"[resume] loading {ck}")
        # map_location="cpu", NOT "cuda": seeding the whole checkpoint onto the card
        # and then copying into the masters (which already own that memory) needs
        # the file size in free VRAM twice over -- the exact OOM sow-ternary's
        # session 2 hit. load_state_dict casts per tensor, so CPU staging is free.
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"])
        n_masters = masters_load_state_dict(model, sd["masters"])
        opt.load_state_dict(sd["opt"])
        step, tokens_seen = sd["step"], sd["tokens_seen"]
        try:
            torch.set_rng_state(sd["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in sd["cuda_rng"]])
        except Exception as e:
            print(f"[resume] rng restore skipped: {e}")
        del sd
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[resume] step={step} tokens={tokens_seen:,} masters={n_masters} "
              f"cuda after load: {torch.cuda.memory_allocated()/1e9:.2f}GB allocated "
              f"/ {torch.cuda.memory_reserved()/1e9:.2f}GB reserved")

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
        set_lr_v3(model, opt, cfg, lr)

        x, y = sampler.get_batch(step, "cuda")
        loss = forward_and_loss(model, x, y, cfg, cfg["grad_cp"])

        opt.zero_grad(set_to_none=True)
        # The int8 masters step INSIDE backward -- each one the moment its own dw
        # exists, then the dw is dropped. That is what the whole design buys, and it
        # also means clip_grad_norm_ below only ever sees the fp32 remainder: a
        # global norm over all parameters would need every grad alive at once.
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
            print(msg, flush=True)
            log_f.write(f"{step},{loss_ema:.4f},{lr:.3e},{kt_ema or 0:.2f},{tokens_seen},{vram:.2f},{elapsed_min:.2f}\n")
            log_f.flush()
            if wb:
                wb.log({"loss": loss_ema, "lr": lr, "kt/s": kt_ema or 0, "Mtokens": tokens_seen / 1e6}, step=step)

        if not cfg["smoke"] and (time.time() - t_last_ckpt) / 60 > cfg["ckpt_every_min"]:
            save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=cfg["keep_prev"])
            t_last_ckpt = time.time()

    # final saves
    if not cfg["smoke"]:
        save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=cfg["keep_prev"])
        atomic_save(model.state_dict(), os.path.join(out_dir, "sow-math-final.pth"))
        print(f"[final] weights -> {os.path.join(out_dir, 'sow-math-final.pth')}")
    log_f.close()
    if wb:
        wb.finish()

    total_min = (time.time() - t_start) / 60
    print(f"[done] steps={step} tokens={tokens_seen:,} elapsed={total_min:.1f}min avg={kt_ema or 0:.2f}kt/s")
    if cfg["smoke"]:
        vram = torch.cuda.max_memory_allocated() / 1e9
        ok = first_loss is not None and loss_ema is not None and loss_ema < first_loss - 0.5
        print(f"[smoke] first_loss={first_loss:.3f} last_ema={loss_ema:.3f} kt/s={kt_ema or 0:.2f} vram={vram:.1f}GB")
        print(f"[smoke] LOSS DECREASING: {'OK' if ok else 'FAIL'}")
        print(f"[smoke] planner predicted {pred_peak:.2f}GB vs measured {vram:.2f}GB "
              f"(delta {vram - pred_peak:+.2f}GB). The planner is calibrated on the P100, where the 6 "
              f"fit points land within +-0.12GB; another card carries a different CUDA context cost.")
        # session estimate at measured throughput
        if kt_ema:
            usable_h = 8.0  # 9h Kaggle limit minus compile/setup/save margin
            est = kt_ema * 1000 * usable_h * 3600
            print(f"[smoke] estimated tokens in {usable_h}h usable: {est/1e6:.0f}M "
                  f"= {est/ADD8M_EPOCH_TOKENS:.1%} of one ADD_base_8M epoch, which is "
                  f"{ADD8M_EPOCH_TOKENS/1e6:.0f}M tokens over "
                  f"{math.ceil(ADD8M_EPOCH_TOKENS/max(1.0, est))} sessions at this rate")
            print(f"[smoke] -> exit_tokens must be the TOTAL over all sessions: "
                  f"{ADD8M_EPOCH_TOKENS} for one epoch")

if __name__ == "__main__":
    main()
