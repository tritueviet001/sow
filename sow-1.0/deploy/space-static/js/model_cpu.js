// Pure-JS reference forward pass for the sow-ternary RWKV-7 backbone — a line-by-line
// port of SowTernaryRNN in engines/sow_ternary/sow_ternary_infer.py, kept isomorphic
// (plain Float32Array in, Float32Array out — no DOM, no WebGPU) so it runs unmodified
// in Node for numeric verification against the Python engine (see tools/verify_cpu.mjs)
// and, if ever needed, as an in-page correctness oracle for the WebGPU engine.
//
// This module is NOT the shipped inference path — deploy/space-static ships the fully
// GPU-resident engine in js/fused.js (one command encoder per token, chaining every
// layer's WGSL kernels with a single readback) per the user's ask to run inference on
// WebGPU, not on the CPU/JS main thread. Keep the two numerically identical: every op
// here has a WGSL counterpart in fused.js with the same name in a comment.

export function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
export function softplus(x) { return x > 20 ? x : Math.log1p(Math.exp(x)); } // matches F.softplus numerics closely enough for f32-level agreement

export function layerNorm(x, w, b, eps = 1e-5) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) { const d = x[i] - mean; variance += d * d; }
  variance /= n;
  const inv = 1 / Math.sqrt(variance + eps);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
  return out;
}

// x is (H*N,), normalized per head (H groups of N), eps=64e-5 — matches group_norm()
// in sow_ternary_infer.py (nn.functional-style GroupNorm over each head's N channels).
export function groupNorm(x, w, b, H, eps = 64e-5) {
  const N = x.length / H;
  const out = new Float32Array(x.length);
  for (let h = 0; h < H; h++) {
    const off = h * N;
    let mean = 0;
    for (let i = 0; i < N; i++) mean += x[off + i];
    mean /= N;
    let variance = 0;
    for (let i = 0; i < N; i++) { const d = x[off + i] - mean; variance += d * d; }
    variance /= N;
    const inv = 1 / Math.sqrt(variance + eps);
    for (let i = 0; i < N; i++) out[off + i] = (x[off + i] - mean) * inv * w[off + i] + b[off + i];
  }
  return out;
}

// activation_quant: int8 fake-quant with per-vector (whole vector, since x is 1-D here)
// absmax scaling — matches sow_ternary_quant.activation_quant exactly.
export function activationQuant(x) {
  let amax = 1e-5;
  for (let i = 0; i < x.length; i++) { const a = Math.abs(x[i]); if (a > amax) amax = a; }
  const s = 127.0 / amax;
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    let q = Math.round(x[i] * s);
    if (q > 127) q = 127; else if (q < -128) q = -128;
    out[i] = q / s;
  }
  return out;
}

// y[o] = sum_i W[o,i]*x[i] — W stored row-major (out,in), the nn.Linear convention every
// backbone matrix uses (att r/k/v/o, ffn k/v).
export function linear(W, outDim, inDim, x) {
  const out = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let acc = 0;
    const base = o * inDim;
    for (let i = 0; i < inDim; i++) acc += W[base + i] * x[i];
    out[o] = acc;
  }
  return out;
}

// y[j] = sum_i x[i]*W[i,j] — W stored row-major (in,out), the LoRA-style matrices
// (w1/w2, a1/a2, v1/v2, g1/g2) used as `x @ W` in the Python source.
export function vecMat(x, W, inDim, outDim) {
  const out = new Float32Array(outDim);
  for (let j = 0; j < outDim; j++) {
    let acc = 0;
    for (let i = 0; i < inDim; i++) acc += x[i] * W[i * outDim + j];
    out[j] = acc;
  }
  return out;
}

export class SowTernaryCPU {
  constructor(tensors, arch) {
    this.t = tensors; // Map<name, {data: Float32Array, shape:number[]}>
    this.arch = arch;
    this.H = arch.n_head;
    this.N = arch.head_size;
    this.C = arch.n_embd;
  }

  g(name) { const e = this.t.get(name); if (!e) throw new Error(`missing tensor ${name}`); return e.data; }
  shape(name) { return this.t.get(name).shape; }

  newState() {
    const layers = [];
    for (let i = 0; i < this.arch.n_layer; i++) {
      layers.push({
        xPrevAtt: new Float32Array(this.C),
        S: new Float32Array(this.H * this.N * this.N),
        xPrevFfn: new Float32Array(this.C),
      });
    }
    return layers;
  }

  timeMixing(i, x, S, xPrev, vFirst) {
    const p = `blocks.${i}.att.`;
    const C = this.C, H = this.H, N = this.N;
    const xx = new Float32Array(C);
    for (let k = 0; k < C; k++) xx[k] = xPrev[k] - x[k];

    const mix = (name) => {
      const m = this.g(p + name);
      const out = new Float32Array(C);
      for (let k = 0; k < C; k++) out[k] = x[k] + xx[k] * m[k];
      return out;
    };
    const xr = mix("x_r"), xw = mix("x_w"), xk = mix("x_k"), xv = mix("x_v"), xa = mix("x_a"), xg = mix("x_g");

    const r = linear(this.g(p + "receptance.weight"), C, C, activationQuant(xr));

    const w1 = this.g(p + "w1"), w2 = this.g(p + "w2");
    const lowrankW = this.shape(p + "w1")[1];
    const wPre = vecMat(xw, w1, C, lowrankW).map(Math.tanh);
    const wProj = vecMat(wPre, w2, lowrankW, C);
    const w0 = this.g(p + "w0");
    const w = new Float32Array(C);
    for (let k = 0; k < C; k++) w[k] = -softplus(-(w0[k] + wProj[k])) - 0.5;

    let k = linear(this.g(p + "key.weight"), C, C, activationQuant(xk));
    let v = linear(this.g(p + "value.weight"), C, C, activationQuant(xv));
    if (i === 0) {
      vFirst = v.slice();
    } else {
      const v1 = this.g(p + "v1"), v2 = this.g(p + "v2");
      const lowrankV = this.shape(p + "v1")[1];
      const vGatePre = vecMat(xv, v1, C, lowrankV);
      const vGate = vecMat(vGatePre, v2, lowrankV, C);
      const v0 = this.g(p + "v0");
      for (let kk = 0; kk < C; kk++) v[kk] = v[kk] + (vFirst[kk] - v[kk]) * sigmoid(v0[kk] + vGate[kk]);
    }

    const a1 = this.g(p + "a1"), a2 = this.g(p + "a2");
    const lowrankA = this.shape(p + "a1")[1];
    const aGatePre = vecMat(xa, a1, C, lowrankA);
    const aGate = vecMat(aGatePre, a2, lowrankA, C);
    const a0 = this.g(p + "a0");
    const a = new Float32Array(C);
    for (let kk = 0; kk < C; kk++) a[kk] = sigmoid(a0[kk] + aGate[kk]);

    const g1 = this.g(p + "g1"), g2 = this.g(p + "g2");
    const lowrankG = this.shape(p + "g1")[1];
    const gPre = vecMat(xg, g1, C, lowrankG).map(sigmoid);
    const gGate = vecMat(gPre, g2, lowrankG, C);

    const kK = this.g(p + "k_k");
    let kk_ = new Float32Array(C);
    for (let idx = 0; idx < C; idx++) kk_[idx] = k[idx] * kK[idx];
    // L2-normalize per head (H groups of N).
    for (let h = 0; h < H; h++) {
      const off = h * N;
      let sq = 0;
      for (let n = 0; n < N; n++) sq += kk_[off + n] * kk_[off + n];
      const inv = 1 / Math.max(Math.sqrt(sq), 1e-12);
      for (let n = 0; n < N; n++) kk_[off + n] *= inv;
    }
    const kA = this.g(p + "k_a");
    for (let idx = 0; idx < C; idx++) k[idx] = k[idx] * (1 + (a[idx] - 1) * kA[idx]);

    // State recurrence, per head: S[h,i,j] = S[h,i,j]*decay[h,j]
    //   + (sum_m S[h,i,m]*(-kk[h,m])) * (kk*a)[h,j] + v[h,i]*k[h,j]
    // y[h,i] = sum_j S_new[h,i,j]*r[h,j]
    const newS = new Float32Array(H * N * N);
    const y = new Float32Array(C);
    for (let h = 0; h < H; h++) {
      const off = h * N;
      const decay = new Float32Array(N);
      for (let n = 0; n < N; n++) decay[n] = Math.exp(-Math.exp(w[off + n]));
      const kkA = new Float32Array(N);
      for (let n = 0; n < N; n++) kkA[n] = kk_[off + n] * a[off + n];

      const sBase = h * N * N;
      for (let ii = 0; ii < N; ii++) {
        let dot = 0; // sum_m S[h,i,m] * (-kk[h,m])
        const rowBase = sBase + ii * N;
        for (let m = 0; m < N; m++) dot += S[rowBase + m] * (-kk_[off + m]);
        let yi = 0;
        for (let j = 0; j < N; j++) {
          const sNew = S[rowBase + j] * decay[j] + dot * kkA[j] + v[off + ii] * k[off + j];
          newS[rowBase + j] = sNew;
          yi += sNew * r[off + j];
        }
        y[off + ii] = yi;
      }
    }

    const lnXw = this.g(p + "ln_x.weight"), lnXb = this.g(p + "ln_x.bias");
    let yNorm = groupNorm(y, lnXw, lnXb, H);

    const rK = this.g(p + "r_k");
    for (let h = 0; h < H; h++) {
      const off = h * N;
      let rk = 0;
      for (let n = 0; n < N; n++) rk += r[off + n] * k[off + n] * rK[off + n];
      for (let n = 0; n < N; n++) yNorm[off + n] += rk * v[off + n];
    }

    const yg = new Float32Array(C);
    for (let idx = 0; idx < C; idx++) yg[idx] = yNorm[idx] * gGate[idx];
    const ygQ = activationQuant(yg);
    const out = linear(this.g(p + "output.weight"), C, C, ygQ);

    return { out, newS, newXPrev: x, vFirst, ygQ, r, k, v, a };
  }

  channelMixing(i, x, xPrev) {
    const p = `blocks.${i}.ffn.`;
    const C = this.C;
    const xk = this.g(p + "x_k");
    const mixed = new Float32Array(C);
    for (let k = 0; k < C; k++) mixed[k] = x[k] + (xPrev[k] - x[k]) * xk[k];

    const keyShape = this.shape(p + "key.weight");
    const hidden = keyShape[0];
    let h = linear(this.g(p + "key.weight"), hidden, C, activationQuant(mixed));
    for (let k = 0; k < hidden; k++) { const r = Math.max(h[k], 0); h[k] = r * r; }
    const out = linear(this.g(p + "value.weight"), C, hidden, activationQuant(h));
    return { out, newXPrev: x };
  }

  forward(token, state) {
    const C = this.C;
    const embRow = this.g("emb.weight").subarray(token * C, token * C + C);
    let x = layerNorm(embRow, this.g("blocks.0.ln0.weight"), this.g("blocks.0.ln0.bias"));
    let vFirst = null;
    for (let i = 0; i < this.arch.n_layer; i++) {
      const st = state[i];
      const xn = layerNorm(x, this.g(`blocks.${i}.ln1.weight`), this.g(`blocks.${i}.ln1.bias`));
      const tm = this.timeMixing(i, xn, st.S, st.xPrevAtt, vFirst);
      vFirst = tm.vFirst;
      st.S = tm.newS; st.xPrevAtt = tm.newXPrev;
      const x2 = new Float32Array(C);
      for (let k = 0; k < C; k++) x2[k] = x[k] + tm.out[k];

      const xn2 = layerNorm(x2, this.g(`blocks.${i}.ln2.weight`), this.g(`blocks.${i}.ln2.bias`));
      const cm = this.channelMixing(i, xn2, st.xPrevFfn);
      st.xPrevFfn = cm.newXPrev;
      x = new Float32Array(C);
      for (let k = 0; k < C; k++) x[k] = x2[k] + cm.out[k];
    }
    x = layerNorm(x, this.g("ln_out.weight"), this.g("ln_out.bias"));
    const headShape = this.shape("head.weight");
    const logits = linear(this.g("head.weight"), headShape[0], C, x);
    return logits;
  }
}
