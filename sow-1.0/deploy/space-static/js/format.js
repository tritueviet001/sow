// Parses the binary format written by deploy/export_web_weights.py:
//   [u32 LE header length][UTF-8 JSON header][raw tensor bytes, 4-byte padded]
// Isomorphic (Node for the CPU verification tool, browser for the real Space) —
// takes/returns plain ArrayBuffer/TypedArray, no fetch or fs in here.

export function parseWeights(buf) {
  const dv = new DataView(buf);
  const headerLen = dv.getUint32(0, true);
  const headerJson = new TextDecoder("utf-8").decode(new Uint8Array(buf, 4, headerLen));
  const header = JSON.parse(headerJson);
  const blobStart = 4 + headerLen;
  const tensors = new Map();
  for (const [name, t] of Object.entries(header.tensors)) {
    tensors.set(name, { ...t, byteOffset: blobStart + t.offset });
  }
  return { arch: header.arch, tensors, buf };
}

// IEEE-754 binary16 -> JS number (float64, exact for every value fp16 can hold).
export function fp16ToNumber(h) {
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * f * Math.pow(2, -24);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * (1 + f / 1024) * Math.pow(2, e - 15);
}

// 2-bit ternary code -> value, indexed by the raw 2-bit pattern — mirrors
// sow_ternary_packed_io._UNPACK_LUT = [0, 1, -1, 0] (0b00, 0b01, 0b10, 0b11).
const TERNARY_LUT = [0, 1, -1, 0];

// Dense fp16 tensor -> Float32Array of its values (decoded once, reused every step).
export function readDense(w, t) {
  const bytes = new Uint8Array(w.buf, t.byteOffset, t.length);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = t.length / 2;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = fp16ToNumber(dv.getUint16(i * 2, true));
  return out;
}

// Rows [rowStart, rowStart+rowCount) of a dense fp16 tensor, decoded straight out of the
// source bytes. head.weight is 96 MiB of fp16 that expands to 192 MiB of f32 — over the
// 128 MiB per-binding limit mobile GPUs report, and a lot of tab memory on a phone — so it
// is uploaded in row-chunks. Decoding per chunk (instead of readDense + slice) means the
// full f32 expansion never exists at once.
export function readDenseRows(w, t, rowStart, rowCount) {
  const inDim = t.shape[1];
  const n = rowCount * inDim;
  const bytes = new Uint8Array(w.buf, t.byteOffset + rowStart * inDim * 2, n * 2);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = fp16ToNumber(dv.getUint16(i * 2, true));
  return out;
}

// Ternary tensor -> Float32Array already scaled by alpha (values in {-alpha, 0, +alpha}),
// same as what weight_quant(w) / export_packed()'s "packed" branch represents.
export function readTernary(w, t) {
  const n = t.shape.reduce((a, b) => a * b, 1);
  const packed = new Uint8Array(w.buf, t.byteOffset, t.length);
  const out = new Float32Array(n);
  const alpha = t.alpha;
  for (let k = 0; k < n; k++) {
    const byte = packed[k >> 2];
    const bits = (byte >> ((k & 3) * 2)) & 0b11;
    out[k] = TERNARY_LUT[bits] * alpha;
  }
  return out;
}

// Decode every tensor up front into plain Float32Array (dequantized) — simplest and
// fast enough (a few hundred MB of fp16/2-bit unpacks to f32 happens once at load).
export function decodeAll(w) {
  const out = new Map();
  for (const [name, t] of w.tensors) {
    out.set(name, { data: t.kind === "ternary" ? readTernary(w, t) : readDense(w, t), shape: t.shape });
  }
  return out;
}
