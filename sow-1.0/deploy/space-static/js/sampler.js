// Port of sample() in engines/sow_ternary/sow_ternary_infer.py: temperature<=0 is
// greedy argmax, otherwise softmax -> nucleus (top-p) cutoff -> multinomial draw.
export function sample(logits, temperature, topP, rng = Math.random) {
  if (temperature <= 0) {
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }

  const n = logits.length;
  const scaled = new Float64Array(n);
  let max = -Infinity;
  for (let i = 0; i < n; i++) { scaled[i] = logits[i] / temperature; if (scaled[i] > max) max = scaled[i]; }
  let sum = 0;
  for (let i = 0; i < n; i++) { scaled[i] = Math.exp(scaled[i] - max); sum += scaled[i]; }
  for (let i = 0; i < n; i++) scaled[i] /= sum;

  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => scaled[b] - scaled[a]);
  let cum = 0, cutoff = n;
  for (let k = 0; k < n; k++) {
    cum += scaled[order[k]];
    if (cum >= topP) { cutoff = k + 1; break; }
  }
  let kept = 0;
  for (let k = 0; k < cutoff; k++) kept += scaled[order[k]];

  const r = rng() * kept;
  let acc = 0;
  for (let k = 0; k < cutoff; k++) {
    acc += scaled[order[k]];
    if (acc >= r) return order[k];
  }
  return order[cutoff - 1];
}
