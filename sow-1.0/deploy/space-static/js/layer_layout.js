// One combined "layer params" buffer holds every small per-layer dense tensor (norms,
// time-mix coefficients, LoRA-style gate matrices) back to back, same layout for every
// layer, so js/fused.js can bind a *sub-range* of one big GPU buffer per layer instead of
// juggling 25+ separate buffers per kernel — WebGPU only guarantees 8 storage buffers per
// shader stage by default (16 on this hardware, still not enough for that many tensors).
//
// The offsets computed here are also spliced into the WGSL source as literal constants
// (see fused.js) — one function builds the layout, both the packer and the shader read it,
// so they cannot drift apart.
export function buildLayerLayout(C, rankW, rankA, rankV, rankG) {
  let off = 0;
  const at = {};
  const add = (name, size) => { at[name] = off; off += size; };
  add("LN1_W", C); add("LN1_B", C);
  add("LN2_W", C); add("LN2_B", C);
  add("X_R", C); add("X_W", C); add("X_K", C); add("X_V", C); add("X_A", C); add("X_G", C);
  add("W0", C); add("W1", C * rankW); add("W2", rankW * C);
  add("A0", C); add("A1", C * rankA); add("A2", rankA * C);
  add("V0", C); add("V1", C * rankV); add("V2", rankV * C);
  add("G1", C * rankG); add("G2", rankG * C);
  add("K_K", C); add("K_A", C); add("R_K", C);
  add("LN_X_W", C); add("LN_X_B", C);
  add("FFN_X_K", C);
  at.STRIDE = off;
  return at;
}

// Packs one layer's already-decoded tensors (Float32Array, from format.readDense) into its
// slice of the combined buffer, at `layout.STRIDE * layerIndex`.
export function packLayerParams(dst, layerIndex, layout, get) {
  const base = layerIndex * layout.STRIDE;
  const put = (key, name) => dst.set(get(name), base + layout[key]);
  put("LN1_W", "ln1.weight"); put("LN1_B", "ln1.bias");
  put("LN2_W", "ln2.weight"); put("LN2_B", "ln2.bias");
  put("X_R", "att.x_r"); put("X_W", "att.x_w"); put("X_K", "att.x_k");
  put("X_V", "att.x_v"); put("X_A", "att.x_a"); put("X_G", "att.x_g");
  put("W0", "att.w0"); put("W1", "att.w1"); put("W2", "att.w2");
  put("A0", "att.a0"); put("A1", "att.a1"); put("A2", "att.a2");
  put("V0", "att.v0"); put("V1", "att.v1"); put("V2", "att.v2");
  put("G1", "att.g1"); put("G2", "att.g2");
  put("K_K", "att.k_k"); put("K_A", "att.k_a"); put("R_K", "att.r_k");
  put("LN_X_W", "att.ln_x.weight"); put("LN_X_B", "att.ln_x.bias");
  put("FFN_X_K", "ffn.x_k");
}
