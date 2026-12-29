// The two WGSL matvec kernels (ternary-packed backbone weights, dense head.weight) and
// the device/tensor bookkeeping js/fused.js builds its fully GPU-resident pipeline on top
// of. GpuBackbone itself only registers tensors and exposes their pipeline/weight buffer/
// alpha — js/fused.js creates its own bind groups against those for the chained-encoder
// design (see fused.js's file comment for why: one submit + one readback per token, not
// one round trip per matvec). GpuBackbone.linear() (await one matvec, get the answer back)
// is unused by the shipped app now but kept as a quick debugging/comparison tool — it's
// how the original per-call hybrid design worked before fused.js replaced it.
//
// Ternary weights are uploaded exactly as exported: 2-bit packed codes (4 codes/byte,
// 16/u32) plus one f32 alpha scale per tensor, unpacked on the fly inside the shader —
// keeping them packed on the GPU (instead of pre-expanding to f32) is what keeps VRAM
// for the 72 backbone matrices under ~10 MB instead of ~150 MB.
import { readDenseRows } from "./format.js";

const TERNARY_WGSL = `
struct Params { outDim: u32, inDim: u32, alpha: f32, _pad: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> packed: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
const LANES_PER_OUTPUT: u32 = 32u;
const OUTPUTS_PER_WORKGROUP: u32 = 8u;
var<workgroup> partial: array<f32, 256>;

fn code_at(flatIdx: u32) -> f32 {
  let word = packed[flatIdx >> 4u];
  let bits = (word >> ((flatIdx & 15u) * 2u)) & 3u;
  if (bits == 1u) { return 1.0; }
  if (bits == 2u) { return -1.0; }
  return 0.0;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
  let lane = lid.x & 31u;
  let o = group.x * OUTPUTS_PER_WORKGROUP + (lid.x >> 5u);
  var acc: f32 = 0.0;
  if (o < params.outDim) {
    let base = o * params.inDim;
    for (var i: u32 = lane; i < params.inDim; i = i + LANES_PER_OUTPUT) {
      acc = acc + code_at(base + i) * x[i];
    }
  }
  partial[lid.x] = acc;
  workgroupBarrier();
  var stride: u32 = LANES_PER_OUTPUT / 2u;
  loop {
    if (stride == 0u) { break; }
    if (lane < stride) { partial[lid.x] = partial[lid.x] + partial[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lane == 0u && o < params.outDim) { y[o] = partial[lid.x] * params.alpha; }
}`;

const DENSE_WGSL = `
struct Params { outDim: u32, inDim: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
const LANES_PER_OUTPUT: u32 = 32u;
const OUTPUTS_PER_WORKGROUP: u32 = 8u;
var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
  let lane = lid.x & 31u;
  let o = group.x * OUTPUTS_PER_WORKGROUP + (lid.x >> 5u);
  var acc: f32 = 0.0;
  if (o < params.outDim) {
    let base = o * params.inDim;
    for (var i: u32 = lane; i < params.inDim; i = i + LANES_PER_OUTPUT) {
      acc = acc + w[base + i] * x[i];
    }
  }
  partial[lid.x] = acc;
  workgroupBarrier();
  var stride: u32 = LANES_PER_OUTPUT / 2u;
  loop {
    if (stride == 0u) { break; }
    if (lane < stride) { partial[lid.x] = partial[lid.x] + partial[lid.x + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lane == 0u && o < params.outDim) { y[o] = partial[lid.x]; }
}`;

// On Linux, Chrome/Chromium's WebGPU backend needs Vulkan explicitly turned on — Chrome
// reports "WebGPU: Hardware accelerated" on chrome://gpu as a compile-time capability, but
// requestAdapter() still returns null at runtime until the flags below are flipped, with
// no other signal why. This message is the fix, not just the symptom, because there is no
// way to force this from page code — it is a one-time browser setting, not a page bug.
const NO_ADAPTER_HELP =
  "không xin được WebGPU adapter. Nếu đang dùng Chrome/Chromium trên Linux: mở " +
  "chrome://flags/#enable-unsafe-webgpu và chrome://flags/#enable-vulkan, bật cả hai " +
  "(Enabled/Vulkan), rồi khởi động lại trình duyệt. Nếu vẫn không được, thử Chrome/Edge " +
  "bản mới nhất trên Windows hoặc macOS — WebGPU ổn định hơn ở đó.";

export async function requestGpuDevice() {
  if (!("gpu" in navigator)) throw new Error("navigator.gpu missing — trình duyệt không hỗ trợ WebGPU");
  // Prefer a discrete/high-throughput adapter when the system exposes both an integrated
  // and a discrete GPU. Browsers may still choose their platform default when several
  // discrete adapters are present, but this avoids asking for a battery-saving adapter.
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error(NO_ADAPTER_HELP);

  // requestDevice() defaults to the spec's minimum limits (128 MiB per storage buffer
  // binding) regardless of what the adapter actually supports — head.weight alone is a
  // ~200 MB single binding (65536x768 f32), so without asking for the adapter's real
  // limits here it silently binds a truncated/invalid buffer and the model outputs
  // garbage with no thrown error (only a GPU validation warning in the console).
  const need = ["maxStorageBufferBindingSize", "maxBufferSize", "maxStorageBuffersPerShaderStage",
                "maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupSizeX"];
  const requiredLimits = {};
  for (const k of need) requiredLimits[k] = adapter.limits[k];
  const device = await adapter.requestDevice({ requiredLimits });

  // WebGPU validation failures (a shader over the adapter's workgroup limit, a binding over
  // its maxStorageBufferBindingSize) are NOT thrown — the call returns an invalid object
  // and the run silently produces nothing. Logging them here is the difference between a
  // blank "loading…" and a message saying which limit was exceeded.
  device.addEventListener("uncapturederror", (e) => {
    console.error("[webgpu] uncaptured error:", e.error.message);
  });
  return device;
}

const MAX_IN = 4096;   // covers every GPU-offloaded matvec's input width (max is ffn.value at 3072)
const MAX_OUT = 65536; // covers head.weight's output width (the largest)
// Upper bound on one dense weight binding. Mobile GPUs report maxStorageBufferBindingSize
// of 128 MiB (and sometimes maxBufferSize of 256 MiB), which head.weight's 192 MiB f32
// expansion exceeds — so dense tensors are uploaded in row-chunks under this cap.
const DENSE_CHUNK_CAP = 64 * 1024 * 1024;

export class GpuBackbone {
  constructor(device) {
    this.device = device;
    this.ternaryPipeline = device.createComputePipeline({
      layout: "auto", compute: { module: device.createShaderModule({ code: TERNARY_WGSL }), entryPoint: "main" },
    });
    this.densePipeline = device.createComputePipeline({
      layout: "auto", compute: { module: device.createShaderModule({ code: DENSE_WGSL }), entryPoint: "main" },
    });

    this.xBuf = device.createBuffer({ size: MAX_IN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.yBuf = device.createBuffer({ size: MAX_OUT * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.readBuf = device.createBuffer({ size: MAX_OUT * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    this.ops = new Map(); // name -> {kind, outDim, inDim, alpha, uniformBuf, bindGroup}
  }

  // Registers one backbone tensor for GPU execution. `t` is the {kind,shape,alpha,...}
  // descriptor from format.parseWeights; `w` is that same parsed-weights object (needed
  // by readDense for the dense case).
  addTensor(name, w, t) {
    const device = this.device;
    const [outDim, inDim] = t.shape;

    // `chunks` is the unit js/fused.js binds and dispatches: one entry for anything that
    // fits a single binding (every ternary matrix, all ~10 MB together) and several for an
    // oversized dense tensor like head.weight, each covering a row range and writing its
    // own slice of the output. See DENSE_CHUNK_CAP.
    const chunks = [];
    let weightBuf, pipeline, alpha = 0;

    if (t.kind === "ternary") {
      const packed = new Uint8Array(w.buf, t.byteOffset, t.length);
      // Pad to a multiple of 4 bytes so it reads cleanly as array<u32> in WGSL.
      const padded = new Uint8Array(Math.ceil(packed.length / 4) * 4);
      padded.set(packed);
      weightBuf = device.createBuffer({
        size: padded.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(weightBuf, 0, padded);
      alpha = t.alpha;
      pipeline = this.ternaryPipeline;
      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uniformBuf, 0, new Uint32Array([outDim, inDim, 0, 0]));
      device.queue.writeBuffer(uniformBuf, 8, new Float32Array([alpha]));
      chunks.push({ pipeline, weightBuf, uniformBuf, outDim, inDim, alpha, rowOffset: 0 });
    } else {
      pipeline = this.densePipeline;
      const cap = Math.min(device.limits.maxStorageBufferBindingSize,
                           device.limits.maxBufferSize, DENSE_CHUNK_CAP);
      // Row counts are rounded down to 64 so every chunk's output offset (rowOffset * 4) is
      // a multiple of 256 — WebGPU requires 256-byte storage-binding offsets, and a plain
      // cap/(inDim*4) lands on arbitrary values that fail validation at bind time.
      const rowsPerChunk = Math.max(64, Math.floor(cap / (inDim * 4) / 64) * 64);
      for (let rowOffset = 0; rowOffset < outDim; rowOffset += rowsPerChunk) {
        const rows = Math.min(rowsPerChunk, outDim - rowOffset);
        const dense = readDenseRows(w, t, rowOffset, rows);
        const chunkBuf = device.createBuffer({
          size: dense.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(chunkBuf, 0, dense);
        const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uniformBuf, 0, new Uint32Array([rows, inDim]));
        if (rowOffset === 0) weightBuf = chunkBuf;
        chunks.push({ pipeline, weightBuf: chunkBuf, uniformBuf, outDim: rows, inDim, alpha: 0, rowOffset });
      }
    }

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: chunks[0].uniformBuf } },
        { binding: 1, resource: { buffer: chunks[0].weightBuf } },
        { binding: 2, resource: { buffer: this.xBuf } },
        { binding: 3, resource: { buffer: this.yBuf } },
      ],
    });

    // weightBuf/alpha/pipeline/outDim/inDim are exposed so js/fused.js can build its own
    // bind groups against custom scratch-buffer ranges (chained-encoder pipeline) instead
    // of this class's fixed xBuf/yBuf (used by the simpler await-per-call `linear()` path).
    // They describe the FIRST chunk; multi-chunk tensors must go through `chunks`.
    this.ops.set(name, { pipeline, outDim, inDim, bindGroup, weightBuf, alpha, kind: t.kind, uniformBuf: chunks[0].uniformBuf, chunks });
  }

  async linear(name, xArray) {
    const op = this.ops.get(name);
    if (!op) throw new Error(`gpu: no tensor registered for ${name}`);
    if (op.chunks.length > 1) {
      throw new Error(`gpu: ${name} is split into ${op.chunks.length} chunks; linear() only drives single-binding tensors`);
    }
    const device = this.device;
    device.queue.writeBuffer(this.xBuf, 0, xArray.buffer, xArray.byteOffset, xArray.byteLength);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(op.pipeline);
    pass.setBindGroup(0, op.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(op.outDim / 8));
    pass.end();
    encoder.copyBufferToBuffer(this.yBuf, 0, this.readBuf, 0, op.outDim * 4);
    device.queue.submit([encoder.finish()]);

    await this.readBuf.mapAsync(GPUMapMode.READ, 0, op.outDim * 4);
    const out = new Float32Array(this.readBuf.getMappedRange(0, op.outDim * 4).slice(0));
    this.readBuf.unmap();
    return out;
  }
}
