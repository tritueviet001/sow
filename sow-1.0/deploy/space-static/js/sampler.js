// Port of sample() in engines/sow_ternary/sow_ternary_infer.py. Top-p used to sort all
// 65k vocabulary entries on every token. The cutoff below uses an in-place quickselect
// over probabilities, then samples the retained set in one scan (O(vocab), no full sort).
export function sample(logits, temperature, topP, rng = Math.random) {
  const n = logits.length;
  if (temperature <= 0 || topP <= 0) {
    let best = 0;
    for (let i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }

  const scaled = new Float64Array(n);
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / temperature;
    scaled[i] = v;
    if (v > max) max = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) { scaled[i] = Math.exp(scaled[i] - max); sum += scaled[i]; }
  for (let i = 0; i < n; i++) scaled[i] /= sum;

  let cutoff = -Infinity;
  let tiesToKeep = n;
  if (topP < 1) {
    const order = new Uint32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
    let lo = 0, hi = n, remaining = topP;
    while (lo < hi) {
      const mid = lo + ((hi - lo) >> 1);
      const a = scaled[order[lo]], b = scaled[order[mid]], c = scaled[order[hi - 1]];
      const pivot = a < b ? (b < c ? b : Math.max(a, c)) : (a < c ? a : Math.max(b, c));
      let gt = lo, i = lo, lt = hi, massGreater = 0, equalCount = 0;
      while (i < lt) {
        const id = order[i], p = scaled[id];
        if (p > pivot) {
          order[i] = order[gt]; order[gt] = id;
          massGreater += p;
          gt++; i++;
        } else if (p < pivot) {
          lt--;
          order[i] = order[lt]; order[lt] = id;
        } else {
          equalCount++; i++;
        }
      }
      const massEqual = pivot * equalCount;
      if (massGreater >= remaining) {
        hi = gt;
      } else if (massGreater + massEqual >= remaining) {
        cutoff = pivot;
        tiesToKeep = Math.max(1, Math.ceil((remaining - massGreater) / pivot));
        break;
      } else {
        remaining -= massGreater + massEqual;
        lo = lt;
      }
    }
  }

  // Sorting is unnecessary for categorical sampling. Keep every probability above the
  // cutoff and the required number of boundary ties in stable token-id order.
  let kept = 0, ties = 0;
  for (let i = 0; i < n; i++) {
    const p = scaled[i];
    if (p > cutoff || (p === cutoff && ties < tiesToKeep)) {
      kept += p;
      if (p === cutoff) ties++;
    }
  }
  const r = rng() * kept;
  let acc = 0, last = 0;
  ties = 0;
  for (let i = 0; i < n; i++) {
    const p = scaled[i];
    if (p > cutoff || (p === cutoff && ties < tiesToKeep)) {
      last = i;
      acc += p;
      if (p === cutoff) ties++;
      if (acc >= r) return i;
    }
  }
  // The normalized mass can differ from one by a few ulps; this is only reachable when
  // rng() is exactly one, but keep a deterministic fallback for custom RNGs.
  return last;
}
