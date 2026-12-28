// Fully GPU-resident forward pass: one command encoder per generated token, chaining
// every layer's kernels back to back, with exactly ONE submit + ONE readback (the final
// logits) per token. This replaces the earlier design (js/model_gpu.js) that called
// GpuBackbone.linear() with `await` for each of the 6 backbone matvecs per layer — correct,
// but 73 separate submit+mapAsync round trips per token, each paying WebGPU's GPU-process
// IPC latency (~4ms measured), so ~92% of wall-clock time was round-trip overhead rather
// than compute. Moving the glue math (norms, gates, the per-head state recurrence) into
// WGSL kernels — instead of reading intermediate results back to JS — cuts that to 1
// round trip per token, at the (correctness) cost of a much larger, harder-to-eyeball set
// of shaders. Every kernel here is a direct line-by-line port of the matching function in
// js/model_cpu.js (already verified against the Python engine), and tools/verify_gpu.mjs-
// style checks (run via the browser console) confirm this engine's greedy-decode token
// ids match js/model_cpu.js exactly before it ships.
import { buildLayerLayout, packLayerParams } from "./layer_layout.js";
import { readDense, readDenseRows } from "./format.js";
import { GpuBackbone } from "./gpu.js";

function wgslCommon(C, H, N, hidden, rankW, rankA, rankV, rankG, L, wg) {
  // The gate LoRA ranks are the only per-thread sub-problem that is not strided, so the
  // workgroup has to be at least this wide or later phases would read gate outputs that
  // were never written.
  const maxRank = Math.max(rankW, rankA, rankV, rankG, 1);
  return `
const C: u32 = ${C}u;
const H: u32 = ${H}u;
const N: u32 = ${N}u;
const HIDDEN: u32 = ${hidden}u;
const RANK_W: u32 = ${rankW}u;
const RANK_A: u32 = ${rankA}u;
const RANK_V: u32 = ${rankV}u;
const RANK_G: u32 = ${rankG}u;

const LN1_W: u32 = ${L.LN1_W}u; const LN1_B: u32 = ${L.LN1_B}u;
const LN2_W: u32 = ${L.LN2_W}u; const LN2_B: u32 = ${L.LN2_B}u;
const X_R: u32 = ${L.X_R}u; const X_W: u32 = ${L.X_W}u; const X_K: u32 = ${L.X_K}u;
const X_V: u32 = ${L.X_V}u; const X_A: u32 = ${L.X_A}u; const X_G: u32 = ${L.X_G}u;
const W0: u32 = ${L.W0}u; const W1: u32 = ${L.W1}u; const W2: u32 = ${L.W2}u;
const A0: u32 = ${L.A0}u; const A1: u32 = ${L.A1}u; const A2: u32 = ${L.A2}u;
const V0: u32 = ${L.V0}u; const V1: u32 = ${L.V1}u; const V2: u32 = ${L.V2}u;
const G1: u32 = ${L.G1}u; const G2: u32 = ${L.G2}u;
const K_K: u32 = ${L.K_K}u; const K_A: u32 = ${L.K_A}u; const R_K: u32 = ${L.R_K}u;
const LN_X_W: u32 = ${L.LN_X_W}u; const LN_X_B: u32 = ${L.LN_X_B}u;
const FFN_X_K: u32 = ${L.FFN_X_K}u;

// quant3 / xwavg sub-block offsets (each block C wide)
const Q_XR: u32 = 0u; const Q_XK: u32 = C; const Q_XV: u32 = 2u*C;
const RAW_XW: u32 = 0u; const RAW_XA: u32 = C; const RAW_XV: u32 = 2u*C; const RAW_XG: u32 = 3u*C;
// rkv sub-block offsets
const R_OFF: u32 = 0u; const K_OFF: u32 = C; const V_OFF: u32 = 2u*C;
// attnScratch sub-block offsets (each block C wide)
const S_WPROJ: u32 = 0u; const S_APROJ: u32 = C; const S_VPROJ: u32 = 2u*C; const S_GGATE: u32 = 3u*C;
const S_AVAL: u32 = 4u*C; const S_KMOD: u32 = 5u*C; const S_KKNORM: u32 = 6u*C;
const S_VBLEND: u32 = 7u*C; const S_Y: u32 = 8u*C; const S_YNORM: u32 = 9u*C;

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn softplus(x: f32) -> f32 { if (x > 20.0) { return x; } return log(1.0 + exp(x)); }
fn q8(v: f32, s: f32) -> f32 { return clamp(round(v * s), -128.0, 127.0) / s; }

// Every glue kernel dispatches ONE workgroup and spreads the vector work across its
// threads (single-threaded glue kernels measured ~930ms/token — a GPU core running scalar
// serial code with no latency-hiding is far slower than a CPU core at the same job, the
// opposite of what the round-trip-elimination math assumed), with workgroupBarrier() at
// each point a later phase depends on an earlier one's output.
//
// WG_SIZE must be >= the largest per-thread sub-problem in these kernels — the gate LoRA
// ranks and H (12 heads) — because those blocks compute one output per thread with no
// striding. Everything sized by C (768) or HIDDEN (3072) is walked with a strided loop
// instead, so WG_SIZE does NOT have to cover the vector: that is what lets this run on
// mobile GPUs, where maxComputeWorkgroupSizeX/maxComputeInvocationsPerWorkgroup is 256
// (Adreno/Mali) rather than the 1024 of a desktop GPU. A workgroup_size(1024) shader is a
// hard pipeline-creation failure ("exceeds the maximum allowed (256, 256, 64)"), not a
// slow path, so the size is picked from device.limits at build time (see FusedRwkv).
// WG_SIZE is a power of two so the sum/max tree reductions bottom out exactly at index 0.
const WG_SIZE: u32 = ${wg}u;
var<workgroup> red: array<f32, ${wg}>;
var<workgroup> pre: array<f32, ${maxRank}>;

fn wg_sum(partial: f32, i: u32) -> f32 {
  red[i] = partial;
  workgroupBarrier();
  var stride: u32 = WG_SIZE / 2u;
  loop {
    if (stride == 0u) { break; }
    if (i < stride) { red[i] = red[i] + red[i + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn wg_max(partial: f32, i: u32) -> f32 {
  red[i] = partial;
  workgroupBarrier();
  var stride: u32 = WG_SIZE / 2u;
  loop {
    if (stride == 0u) { break; }
    if (i < stride) { red[i] = max(red[i], red[i + stride]); }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
`;
}

const LN0_WGSL = (common) => common + `
@group(0) @binding(0) var<storage, read> embRow: array<f32>;
@group(0) @binding(1) var<storage, read> ln0w: array<f32>;
@group(0) @binding(2) var<storage, read> ln0b: array<f32>;
@group(0) @binding(3) var<storage, read_write> xOut: array<f32>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  var sum: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { sum = sum + embRow[k]; }
  let mean = wg_sum(sum, i) / f32(C);
  var sq: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { let d = embRow[k] - mean; sq = sq + d * d; }
  let vr = wg_sum(sq, i) / f32(C);
  let inv = 1.0 / sqrt(vr + 1e-5);
  for (var k: u32 = i; k < C; k = k + WG_SIZE) {
    xOut[k] = (embRow[k] - mean) * inv * ln0w[k] + ln0b[k];
  }
}`;

const ATTN_PRE_WGSL = (common) => common + `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> xPrevAtt: array<f32>;
@group(0) @binding(2) var<storage, read> lp: array<f32>;
@group(0) @binding(3) var<storage, read_write> quant3: array<f32>;
@group(0) @binding(4) var<storage, read_write> xwavg: array<f32>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  var sum: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { sum = sum + x[k]; }
  let mean = wg_sum(sum, i) / f32(C);
  var sq: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { let d = x[k] - mean; sq = sq + d * d; }
  let vr = wg_sum(sq, i) / f32(C);
  let inv = 1.0 / sqrt(vr + 1e-5);

  // Pass 1: the projections themselves plus a per-thread local abs-max of each, so the
  // three max reductions can run once over a strided slice instead of one element/thread.
  var lamR: f32 = 0.0; var lamK: f32 = 0.0; var lamV: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) {
    let xn = (x[k] - mean) * inv * lp[LN1_W + k] + lp[LN1_B + k];
    let xx = xPrevAtt[k] - xn;
    let xr = xn + xx * lp[X_R + k];
    let xk = xn + xx * lp[X_K + k];
    let xv = xn + xx * lp[X_V + k];
    quant3[Q_XR + k] = xr; quant3[Q_XK + k] = xk; quant3[Q_XV + k] = xv;
    xwavg[RAW_XW + k] = xn + xx * lp[X_W + k];
    xwavg[RAW_XA + k] = xn + xx * lp[X_A + k];
    xwavg[RAW_XV + k] = xv;
    xwavg[RAW_XG + k] = xn + xx * lp[X_G + k];
    xPrevAtt[k] = xn;
    lamR = max(lamR, abs(xr));
    lamK = max(lamK, abs(xk));
    lamV = max(lamV, abs(xv));
  }
  let amaxR = wg_max(lamR, i);
  let amaxK = wg_max(lamK, i);
  let amaxV = wg_max(lamV, i);
  let sR = 127.0 / max(amaxR, 1e-5);
  let sK = 127.0 / max(amaxK, 1e-5);
  let sV = 127.0 / max(amaxV, 1e-5);

  // Pass 2: quantize in place from the raw values pass 1 wrote.
  for (var k: u32 = i; k < C; k = k + WG_SIZE) {
    quant3[Q_XR + k] = q8(quant3[Q_XR + k], sR);
    quant3[Q_XK + k] = q8(quant3[Q_XK + k], sK);
    quant3[Q_XV + k] = q8(quant3[Q_XV + k], sV);
  }
}`;

const ATTN_MID_WGSL = (common) => common + `
struct P { is_layer0: u32 };
@group(0) @binding(0) var<uniform> pr: P;
@group(0) @binding(1) var<storage, read> rkv: array<f32>;
@group(0) @binding(2) var<storage, read> xwavg: array<f32>;
@group(0) @binding(3) var<storage, read_write> vFirst: array<f32>;
@group(0) @binding(4) var<storage, read> lp: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> ygQ: array<f32>;
@group(0) @binding(7) var<storage, read_write> sc: array<f32>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;

  // w-gate: wProj = tanh(xw @ w1) @ w2 — stage1 (RANK_W threads) then stage2 (strided).
  if (i < RANK_W) {
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < C; k = k + 1u) { acc = acc + xwavg[RAW_XW + k] * lp[W1 + k * RANK_W + i]; }
    pre[i] = tanh(acc);
  }
  workgroupBarrier();
  for (var t: u32 = i; t < C; t = t + WG_SIZE) {
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < RANK_W; j = j + 1u) { acc = acc + pre[j] * lp[W2 + j * C + t]; }
    sc[S_WPROJ + t] = acc;
  }
  workgroupBarrier();

  // a-gate: aProj = (xa @ a1) @ a2 (no tanh — sigmoid folded in with a0 below).
  if (i < RANK_A) {
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < C; k = k + 1u) { acc = acc + xwavg[RAW_XA + k] * lp[A1 + k * RANK_A + i]; }
    pre[i] = acc;
  }
  workgroupBarrier();
  for (var t: u32 = i; t < C; t = t + WG_SIZE) {
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < RANK_A; j = j + 1u) { acc = acc + pre[j] * lp[A2 + j * C + t]; }
    sc[S_APROJ + t] = acc;
    sc[S_AVAL + t] = sigmoid(lp[A0 + t] + acc);
  }
  workgroupBarrier();

  // v-gate (layers > 0 only) — is_layer0 is workgroup-uniform, so branching around a
  // barrier here is valid WGSL control flow (every invocation takes the same branch).
  if (pr.is_layer0 == 0u) {
    if (i < RANK_V) {
      var acc: f32 = 0.0;
      for (var k: u32 = 0u; k < C; k = k + 1u) { acc = acc + xwavg[RAW_XV + k] * lp[V1 + k * RANK_V + i]; }
      pre[i] = acc;
    }
    workgroupBarrier();
    for (var t: u32 = i; t < C; t = t + WG_SIZE) {
      var acc: f32 = 0.0;
      for (var j: u32 = 0u; j < RANK_V; j = j + 1u) { acc = acc + pre[j] * lp[V2 + j * C + t]; }
      sc[S_VPROJ + t] = acc;
    }
    workgroupBarrier();
  }

  // g-gate: gGate = sigmoid(xg @ g1) @ g2.
  if (i < RANK_G) {
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < C; k = k + 1u) { acc = acc + xwavg[RAW_XG + k] * lp[G1 + k * RANK_G + i]; }
    pre[i] = sigmoid(acc);
  }
  workgroupBarrier();
  for (var t: u32 = i; t < C; t = t + WG_SIZE) {
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < RANK_G; j = j + 1u) { acc = acc + pre[j] * lp[G2 + j * C + t]; }
    sc[S_GGATE + t] = acc;
  }
  workgroupBarrier();

  // v blend (or pass-through + stash v_first on layer 0).
  for (var t: u32 = i; t < C; t = t + WG_SIZE) {
    if (pr.is_layer0 == 1u) {
      sc[S_VBLEND + t] = rkv[V_OFF + t];
      vFirst[t] = rkv[V_OFF + t];
    } else {
      let vv = rkv[V_OFF + t];
      let gate = sigmoid(lp[V0 + t] + sc[S_VPROJ + t]);
      sc[S_VBLEND + t] = vv + (vFirst[t] - vv) * gate;
    }
  }
  workgroupBarrier();

  // kk = L2-normalize(k * k_k) per head (H threads, one head each) — then k_mod (strided).
  if (i < H) {
    let hoff = i * N;
    var sq: f32 = 0.0;
    for (var n: u32 = 0u; n < N; n = n + 1u) {
      let idx = hoff + n;
      let kkv = rkv[K_OFF + idx] * lp[K_K + idx];
      sc[S_KKNORM + idx] = kkv;
      sq = sq + kkv * kkv;
    }
    let invn = 1.0 / max(sqrt(sq), 1e-12);
    for (var n: u32 = 0u; n < N; n = n + 1u) { sc[S_KKNORM + hoff + n] = sc[S_KKNORM + hoff + n] * invn; }
  }
  workgroupBarrier();
  for (var t: u32 = i; t < C; t = t + WG_SIZE) {
    sc[S_KMOD + t] = rkv[K_OFF + t] * (1.0 + (sc[S_AVAL + t] - 1.0) * lp[K_A + t]);
  }
  workgroupBarrier();

  // Per-head state recurrence, strided over (h,ii) pairs — C = H*N of them, each owning
  // (and exclusively writing) one row of its head's NxN state block, so there is no
  // cross-thread dependency here at all.
  for (var t: u32 = i; t < C; t = t + WG_SIZE) {
    let h = t / N;
    let ii = t % N;
    let hoff = h * N;
    let rowBase = h * N * N + ii * N;
    var dot: f32 = 0.0;
    for (var m: u32 = 0u; m < N; m = m + 1u) { dot = dot + state[rowBase + m] * (-sc[S_KKNORM + hoff + m]); }
    var yi: f32 = 0.0;
    for (var j: u32 = 0u; j < N; j = j + 1u) {
      let wv = -softplus(-(lp[W0 + hoff + j] + sc[S_WPROJ + hoff + j])) - 0.5;
      let decay = exp(-exp(wv));
      let kkA = sc[S_KKNORM + hoff + j] * sc[S_AVAL + hoff + j];
      let sNew = state[rowBase + j] * decay + dot * kkA + sc[S_VBLEND + hoff + ii] * sc[S_KMOD + hoff + j];
      state[rowBase + j] = sNew;
      yi = yi + sNew * rkv[R_OFF + hoff + j];
    }
    sc[S_Y + hoff + ii] = yi;
  }
  workgroupBarrier();

  // group_norm(y) + rk-adjust, per head (H threads).
  if (i < H) {
    let hoff = i * N;
    var mean: f32 = 0.0;
    for (var n: u32 = 0u; n < N; n = n + 1u) { mean = mean + sc[S_Y + hoff + n]; }
    mean = mean / f32(N);
    var vr: f32 = 0.0;
    for (var n: u32 = 0u; n < N; n = n + 1u) { let d = sc[S_Y + hoff + n] - mean; vr = vr + d * d; }
    vr = vr / f32(N);
    let inv = 1.0 / sqrt(vr + 64e-5);
    var rk: f32 = 0.0;
    for (var n: u32 = 0u; n < N; n = n + 1u) {
      let idx = hoff + n;
      let yn = (sc[S_Y + idx] - mean) * inv * lp[LN_X_W + idx] + lp[LN_X_B + idx];
      sc[S_YNORM + idx] = yn;
      rk = rk + rkv[R_OFF + idx] * sc[S_KMOD + idx] * lp[R_K + idx];
    }
    for (var n: u32 = 0u; n < N; n = n + 1u) {
      let idx = hoff + n;
      sc[S_YNORM + idx] = sc[S_YNORM + idx] + rk * sc[S_VBLEND + idx];
    }
  }
  workgroupBarrier();

  // yg = y_norm * g_gate, quantized.
  var lam: f32 = 0.0;
  for (var t: u32 = i; t < C; t = t + WG_SIZE) {
    let v = sc[S_YNORM + t] * sc[S_GGATE + t];
    sc[S_YNORM + t] = v;
    lam = max(lam, abs(v));
  }
  let amax = wg_max(lam, i);
  let s = 127.0 / max(amax, 1e-5);
  for (var t: u32 = i; t < C; t = t + WG_SIZE) { ygQ[t] = q8(sc[S_YNORM + t], s); }
}`;

const FFN_GLUE_WGSL = (common) => common + `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> outv: array<f32>;
@group(0) @binding(2) var<storage, read> lp: array<f32>;
@group(0) @binding(3) var<storage, read_write> xPrevFfn: array<f32>;
@group(0) @binding(4) var<storage, read_write> x2: array<f32>;
@group(0) @binding(5) var<storage, read_write> mixedQ: array<f32>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { x2[k] = x[k] + outv[k]; }
  workgroupBarrier();
  var sum: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { sum = sum + x2[k]; }
  let mean = wg_sum(sum, i) / f32(C);
  var sq: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { let d = x2[k] - mean; sq = sq + d * d; }
  let vr = wg_sum(sq, i) / f32(C);
  let inv = 1.0 / sqrt(vr + 1e-5);
  var lam: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) {
    let xn2 = (x2[k] - mean) * inv * lp[LN2_W + k] + lp[LN2_B + k];
    let mixedRaw = xn2 + (xPrevFfn[k] - xn2) * lp[FFN_X_K + k];
    mixedQ[k] = mixedRaw;
    xPrevFfn[k] = xn2;
    lam = max(lam, abs(mixedRaw));
  }
  let amax = wg_max(lam, i);
  let s = 127.0 / max(amax, 1e-5);
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { mixedQ[k] = q8(mixedQ[k], s); }
}`;

const FFN_POST_WGSL = (common) => common + `
@group(0) @binding(0) var<storage, read_write> h: array<f32>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  var localMax: f32 = 1e-5;
  for (var k: u32 = i; k < HIDDEN; k = k + WG_SIZE) {
    let r = max(h[k], 0.0);
    let sq = r * r;
    h[k] = sq;
    localMax = max(localMax, sq);
  }
  let amax = wg_max(localMax, i);
  let s = 127.0 / amax;
  for (var k: u32 = i; k < HIDDEN; k = k + WG_SIZE) { h[k] = q8(h[k], s); }
}`;

const FFN_FINAL_WGSL = (common) => common + `
@group(0) @binding(0) var<storage, read> x2: array<f32>;
@group(0) @binding(1) var<storage, read> ffnOut: array<f32>;
@group(0) @binding(2) var<storage, read_write> xOut: array<f32>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { xOut[k] = x2[k] + ffnOut[k]; }
}`;

const FINAL_LN_WGSL = (common) => common + `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> lnOutW: array<f32>;
@group(0) @binding(2) var<storage, read> lnOutB: array<f32>;
@group(0) @binding(3) var<storage, read_write> xFinal: array<f32>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  var sum: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { sum = sum + x[k]; }
  let mean = wg_sum(sum, i) / f32(C);
  var sq: f32 = 0.0;
  for (var k: u32 = i; k < C; k = k + WG_SIZE) { let d = x[k] - mean; sq = sq + d * d; }
  let vr = wg_sum(sq, i) / f32(C);
  let inv = 1.0 / sqrt(vr + 1e-5);
  for (var k: u32 = i; k < C; k = k + WG_SIZE) {
    xFinal[k] = (x[k] - mean) * inv * lnOutW[k] + lnOutB[k];
  }
}`;

function buf(device, size, usage) {
  return device.createBuffer({ size, usage });
}
const STOR = GPUBufferUsage.STORAGE;
const CDST = GPUBufferUsage.COPY_DST;
const CSRC = GPUBufferUsage.COPY_SRC;
const MAPR = GPUBufferUsage.MAP_READ;
const UNI = GPUBufferUsage.UNIFORM;

// Largest power-of-two workgroup size the device allows (capped at 1024, the desktop
// figure this engine was written against), floored at `need` — the widest sub-problem the
// glue kernels compute one-output-per-thread. Adreno/Mali report 256 here.
function pickWorkgroupSize(device, need) {
  const lim = device.limits;
  const cap = Math.min(lim.maxComputeWorkgroupSizeX, lim.maxComputeInvocationsPerWorkgroup, 1024);
  let wg = 1;
  while (wg * 2 <= cap) wg *= 2;
  if (wg < need) {
    throw new Error(`GPU workgroup limit is ${cap}, this model needs at least ${need}`);
  }
  return wg;
}

export class FusedRwkv {
  constructor(device, gpuBackbone, w) {
    this.device = device;
    this.gpu = gpuBackbone;
    this.arch = w.arch;
    const { n_layer: nLayer, n_embd: C, n_head: H, head_size: N, vocab_size: V } = w.arch;
    this.nLayer = nLayer; this.C = C; this.H = H; this.N = N; this.V = V;

    const hidden = w.tensors.get("blocks.0.ffn.key.weight").shape[0];
    const rankW = w.tensors.get("blocks.0.att.w1").shape[1];
    const rankA = w.tensors.get("blocks.0.att.a1").shape[1];
    const rankV = w.tensors.get("blocks.0.att.v1").shape[1];
    const rankG = w.tensors.get("blocks.0.att.g1").shape[1];
    this.hidden = hidden;
    const layout = buildLayerLayout(C, rankW, rankA, rankV, rankG);
    this.layout = layout;

    // The glue kernels dispatch ONE workgroup whose threads stride over the C/HIDDEN
    // vectors, so the size only has to cover the sub-problems that are not strided: the
    // gate LoRA ranks (128 max) and the H heads (12). Picking it from the device limits is
    // what makes one set of shaders valid on both a desktop GPU (1024) and a phone (256);
    // a hardcoded workgroup_size(1024) is a hard pipeline-creation failure on any adapter
    // reporting less, which is every Adreno/Mali.
    const maxRank = Math.max(rankW, rankA, rankV, rankG, 1);
    const wg = pickWorkgroupSize(device, Math.max(maxRank, H));
    this.wg = wg;

    const common = wgslCommon(C, H, N, hidden, rankW, rankA, rankV, rankG, layout, wg);

    const mk = (src) => device.createComputePipeline({
      layout: "auto",
      compute: {
        module: device.createShaderModule({
          code: src(common).replaceAll("@workgroup_size(1024)", `@workgroup_size(${wg})`),
        }),
        entryPoint: "main",
      },
    });
    this.pLn0 = mk(LN0_WGSL);
    this.pAttnPre = mk(ATTN_PRE_WGSL);
    this.pAttnMid = mk(ATTN_MID_WGSL);
    this.pFfnGlue = mk(FFN_GLUE_WGSL);
    this.pFfnPost = mk(FFN_POST_WGSL);
    this.pFfnFinal = mk(FFN_FINAL_WGSL);
    this.pFinalLn = mk(FINAL_LN_WGSL);

    // Persistent (survive across tokens): recurrent state, x_prev_att, x_prev_ffn — one
    // combined buffer per kind spanning all layers, sliced by layer at bind-group time.
    this.stateBuf = buf(device, nLayer * H * N * N * 4, STOR | CDST | CSRC);
    this.xPrevAttBuf = buf(device, nLayer * C * 4, STOR | CDST | CSRC);
    this.xPrevFfnBuf = buf(device, nLayer * C * 4, STOR | CDST | CSRC);
    // One combined buffer holding every layer's small dense tensors (see layer_layout.js).
    this.layerParamsBuf = buf(device, nLayer * layout.STRIDE * 4, STOR | CDST | CSRC);

    // Per-token scratch, reused every layer (each layer's computation is a strict serial
    // dependency chain, so nothing here needs to be layer-indexed).
    this.xBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.quant3Buf = buf(device, 3 * C * 4, STOR | CDST | CSRC);
    this.xwavgBuf = buf(device, 4 * C * 4, STOR | CDST | CSRC);
    this.rkvBuf = buf(device, 3 * C * 4, STOR | CDST | CSRC);
    this.vFirstBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.ygQBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.outBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.x2Buf = buf(device, C * 4, STOR | CDST | CSRC);
    this.mixedQBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.hBuf = buf(device, hidden * 4, STOR | CDST | CSRC);
    this.ffnOutBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.xFinalBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.attnScratchBuf = buf(device, 10 * C * 4, STOR | CDST | CSRC);
    this.embRowBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.logitsBuf = buf(device, V * 4, STOR | CSRC);
    this.logitsReadBuf = buf(device, V * 4, MAPR | CDST);

    // Globals: ln0.weight/bias, ln_out.weight/bias (not part of any per-layer struct).
    this.ln0w = readDense(w, w.tensors.get("blocks.0.ln0.weight"));
    this.ln0b = readDense(w, w.tensors.get("blocks.0.ln0.bias"));
    this.lnOutW = readDense(w, w.tensors.get("ln_out.weight"));
    this.lnOutB = readDense(w, w.tensors.get("ln_out.bias"));
    this.ln0wBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.ln0bBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.lnOutWBuf = buf(device, C * 4, STOR | CDST | CSRC);
    this.lnOutBBuf = buf(device, C * 4, STOR | CDST | CSRC);
    device.queue.writeBuffer(this.ln0wBuf, 0, this.ln0w);
    device.queue.writeBuffer(this.ln0bBuf, 0, this.ln0b);
    device.queue.writeBuffer(this.lnOutWBuf, 0, this.lnOutW);
    device.queue.writeBuffer(this.lnOutBBuf, 0, this.lnOutB);

    // Emb table stays on the CPU: it's only ever a row lookup (one row of C floats per
    // token), not a matvec, so there is nothing to gain from putting it on the GPU. It is
    // kept in its stored fp16 form and only the row actually being fed gets decoded —
    // expanding the whole 96 MiB table to f32 would park another 192 MiB of heap in the tab.
    this.embSource = w;
    this.embTensor = w.tensors.get("emb.weight");

    this._packLayerParams(w);
    this._buildBindGroups();
  }

  _get(w, name) { return readDense(w, w.tensors.get(name)); }

  _packLayerParams(w) {
    const { nLayer, layout, C } = this;
    const all = new Float32Array(nLayer * layout.STRIDE);
    for (let i = 0; i < nLayer; i++) {
      const p = `blocks.${i}.`;
      const get = (name) => this._get(w, p + name);
      packLayerParams(all, i, layout, get);
    }
    this.device.queue.writeBuffer(this.layerParamsBuf, 0, all);
  }

  _uniformIsLayer0(isLayer0) {
    const b = buf(this.device, 4, UNI | CDST);
    this.device.queue.writeBuffer(b, 0, new Uint32Array([isLayer0 ? 1 : 0]));
    return b;
  }

  _matvecBG(op, xBuf, xOff, yBuf, yOff, ySize) {
    return this.device.createBindGroup({
      layout: op.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: op.uniformBuf } },
        { binding: 1, resource: { buffer: op.weightBuf } },
        { binding: 2, resource: { buffer: xBuf, offset: xOff } },
        { binding: 3, resource: { buffer: yBuf, offset: yOff, size: ySize } },
      ],
    });
  }

  _buildBindGroups() {
    const { device, nLayer, C, N, H } = this;
    this.layers = [];
    for (let i = 0; i < nLayer; i++) {
      const p = `blocks.${i}.`;
      const attnPre = device.createBindGroup({
        layout: this.pAttnPre.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.xBuf } },
          { binding: 1, resource: { buffer: this.xPrevAttBuf, offset: i * C * 4, size: C * 4 } },
          { binding: 2, resource: { buffer: this.layerParamsBuf, offset: i * this.layout.STRIDE * 4, size: this.layout.STRIDE * 4 } },
          { binding: 3, resource: { buffer: this.quant3Buf } },
          { binding: 4, resource: { buffer: this.xwavgBuf } },
        ],
      });
      const rOp = this.gpu.ops.get(p + "att.receptance.weight");
      const kOp = this.gpu.ops.get(p + "att.key.weight");
      const vOp = this.gpu.ops.get(p + "att.value.weight");
      const oOp = this.gpu.ops.get(p + "att.output.weight");
      const fkOp = this.gpu.ops.get(p + "ffn.key.weight");
      const fvOp = this.gpu.ops.get(p + "ffn.value.weight");
      const mvR = this._matvecBG(rOp, this.quant3Buf, 0, this.rkvBuf, 0, C * 4);
      const mvK = this._matvecBG(kOp, this.quant3Buf, C * 4, this.rkvBuf, C * 4, C * 4);
      const mvV = this._matvecBG(vOp, this.quant3Buf, 2 * C * 4, this.rkvBuf, 2 * C * 4, C * 4);

      const uni = this._uniformIsLayer0(i === 0);
      const attnMid = device.createBindGroup({
        layout: this.pAttnMid.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uni } },
          { binding: 1, resource: { buffer: this.rkvBuf } },
          { binding: 2, resource: { buffer: this.xwavgBuf } },
          { binding: 3, resource: { buffer: this.vFirstBuf } },
          { binding: 4, resource: { buffer: this.layerParamsBuf, offset: i * this.layout.STRIDE * 4, size: this.layout.STRIDE * 4 } },
          { binding: 5, resource: { buffer: this.stateBuf, offset: i * H * N * N * 4, size: H * N * N * 4 } },
          { binding: 6, resource: { buffer: this.ygQBuf } },
          { binding: 7, resource: { buffer: this.attnScratchBuf } },
        ],
      });
      const mvOut = this._matvecBG(oOp, this.ygQBuf, 0, this.outBuf, 0, C * 4);

      const ffnGlue = device.createBindGroup({
        layout: this.pFfnGlue.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.xBuf } },
          { binding: 1, resource: { buffer: this.outBuf } },
          { binding: 2, resource: { buffer: this.layerParamsBuf, offset: i * this.layout.STRIDE * 4, size: this.layout.STRIDE * 4 } },
          { binding: 3, resource: { buffer: this.xPrevFfnBuf, offset: i * C * 4, size: C * 4 } },
          { binding: 4, resource: { buffer: this.x2Buf } },
          { binding: 5, resource: { buffer: this.mixedQBuf } },
        ],
      });
      const mvFk = this._matvecBG(fkOp, this.mixedQBuf, 0, this.hBuf, 0, this.hidden * 4);
      const ffnPost = device.createBindGroup({
        layout: this.pFfnPost.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.hBuf } }],
      });
      const mvFv = this._matvecBG(fvOp, this.hBuf, 0, this.ffnOutBuf, 0, C * 4);
      const ffnFinal = device.createBindGroup({
        layout: this.pFfnFinal.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.x2Buf } },
          { binding: 1, resource: { buffer: this.ffnOutBuf } },
          { binding: 2, resource: { buffer: this.xBuf } },
        ],
      });

      this.layers.push({
        attnPre, mvR: { op: rOp, bg: mvR }, mvK: { op: kOp, bg: mvK }, mvV: { op: vOp, bg: mvV },
        attnMid, mvOut: { op: oOp, bg: mvOut }, ffnGlue, mvFk: { op: fkOp, bg: mvFk },
        ffnPost, mvFv: { op: fvOp, bg: mvFv }, ffnFinal,
      });
    }

    this.ln0BG = device.createBindGroup({
      layout: this.pLn0.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.embRowBuf } },
        { binding: 1, resource: { buffer: this.ln0wBuf } },
        { binding: 2, resource: { buffer: this.ln0bBuf } },
        { binding: 3, resource: { buffer: this.xBuf } },
      ],
    });
    this.finalLnBG = device.createBindGroup({
      layout: this.pFinalLn.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.xBuf } },
        { binding: 1, resource: { buffer: this.lnOutWBuf } },
        { binding: 2, resource: { buffer: this.lnOutBBuf } },
        { binding: 3, resource: { buffer: this.xFinalBuf } },
      ],
    });
    // head.weight expands to 192 MiB of f32 — over mobile's per-binding limit — so gpu.js
    // uploads it as row-chunks; each chunk is its own dispatch writing the matching slice
    // of the logits buffer.
    const headChunks = this.gpu.ops.get("head.weight").chunks;
    this.mvHead = headChunks.map((c) => ({
      op: c,
      bg: this._matvecBG(c, this.xFinalBuf, 0, this.logitsBuf, c.rowOffset * 4, c.outDim * 4),
    }));
  }

  // Zeroes the recurrent state — every conversation starts from a fresh state (matches
  // deploy/space/app.py's respond(), which also re-creates state per message).
  newState() {
    const { device, nLayer, C, H, N } = this;
    device.queue.writeBuffer(this.stateBuf, 0, new Float32Array(nLayer * H * N * N));
    device.queue.writeBuffer(this.xPrevAttBuf, 0, new Float32Array(nLayer * C));
    device.queue.writeBuffer(this.xPrevFfnBuf, 0, new Float32Array(nLayer * C));
    return this;
  }

  _dispatch(pass, op, bg) {
    pass.setPipeline(op.pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(op.outDim / 64));
  }

  async forward(token, _state) {
    const { device } = this;
    device.queue.writeBuffer(this.embRowBuf, 0, readDenseRows(this.embSource, this.embTensor, token, 1));

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    pass.setPipeline(this.pLn0); pass.setBindGroup(0, this.ln0BG); pass.dispatchWorkgroups(1);
    for (const l of this.layers) {
      pass.setPipeline(this.pAttnPre); pass.setBindGroup(0, l.attnPre); pass.dispatchWorkgroups(1);
      this._dispatch(pass, l.mvR.op, l.mvR.bg);
      this._dispatch(pass, l.mvK.op, l.mvK.bg);
      this._dispatch(pass, l.mvV.op, l.mvV.bg);
      pass.setPipeline(this.pAttnMid); pass.setBindGroup(0, l.attnMid); pass.dispatchWorkgroups(1);
      this._dispatch(pass, l.mvOut.op, l.mvOut.bg);
      pass.setPipeline(this.pFfnGlue); pass.setBindGroup(0, l.ffnGlue); pass.dispatchWorkgroups(1);
      this._dispatch(pass, l.mvFk.op, l.mvFk.bg);
      pass.setPipeline(this.pFfnPost); pass.setBindGroup(0, l.ffnPost); pass.dispatchWorkgroups(1);
      this._dispatch(pass, l.mvFv.op, l.mvFv.bg);
      pass.setPipeline(this.pFfnFinal); pass.setBindGroup(0, l.ffnFinal); pass.dispatchWorkgroups(1);
    }
    pass.setPipeline(this.pFinalLn); pass.setBindGroup(0, this.finalLnBG); pass.dispatchWorkgroups(1);
    this._dispatch(pass, this.mvHead[0].op, this.mvHead[0].bg);
    for (let h = 1; h < this.mvHead.length; h++) this._dispatch(pass, this.mvHead[h].op, this.mvHead[h].bg);
    pass.end();
    encoder.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, this.V * 4);
    device.queue.submit([encoder.finish()]);

    await this.logitsReadBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.logitsReadBuf.getMappedRange().slice(0));
    this.logitsReadBuf.unmap();
    return out;
  }
}

// Registers every backbone matrix + head.weight with a fresh GpuBackbone (same tensor
// registration js/model_gpu.js used), then builds the fused engine on top of it.
export function buildFusedModel(device, w) {
  const gpuBackbone = new GpuBackbone(device);
  for (const [name, t] of w.tensors) {
    if (t.kind === "ternary" || name === "head.weight") gpuBackbone.addTensor(name, w, t);
  }
  return new FusedRwkv(device, gpuBackbone, w);
}
