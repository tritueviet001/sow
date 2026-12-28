#!/usr/bin/env node
// Numeric verification tool — NOT part of the shipped Space. Runs the pure-JS reference
// engine (js/model_cpu.js) in Node against the exported binary, greedy-decodes a prompt,
// and prints the token ids + text so they can be diffed against the real Python engine:
//
//   python3 engines/sow_ternary/sow_ternary_infer.py --weights <cached .pth> \
//       --prompt "Bạn là ai?" --temperature 0 --max-tokens 40
//   node deploy/space-static/tools/verify_cpu.mjs --prompt "Bạn là ai?" --max-tokens 40
//
// Greedy (temperature 0) removes RNG from the comparison — a correct port must produce
// the exact same token ids, not just similar-looking text.
import { readFile } from "node:fs/promises";
import { parseWeights, decodeAll } from "../js/format.js";
import { Tokenizer, IncrementalUtf8Decoder } from "../js/tokenizer.js";
import { SowTernaryCPU } from "../js/model_cpu.js";

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? dflt : process.argv[i + 1];
}

async function main() {
  const binPath = arg("bin", "data/web_export/sow-ternary-web.bin");
  const vocabPath = arg("vocab", "data/web_export/sow_vocab.json");
  const prompt = arg("prompt", "Bạn là ai?");
  const maxTokens = parseInt(arg("max-tokens", "40"), 10);
  const think = process.argv.includes("--think");

  console.error(`[load] ${binPath}`);
  const buf = (await readFile(binPath)).buffer;
  const w = parseWeights(buf);
  console.error(`[arch] ${JSON.stringify(w.arch)}`);
  const tensors = decodeAll(w);
  const model = new SowTernaryCPU(tensors, w.arch);

  const vocabPairs = JSON.parse(await readFile(vocabPath, "utf-8"));
  const tok = new Tokenizer(vocabPairs);

  const ctx = `User: ${prompt}\n\nAssistant:${think ? " <think" : ""}`;
  const ids = tok.encode(ctx);
  console.error(`[prompt] ${ids.length} tokens`);

  const state = model.newState();
  let logits;
  const t0 = Date.now();
  for (const t of ids) logits = model.forward(t, state);
  console.error(`[prefill] ${((Date.now() - t0) / 1000).toFixed(2)}s`);

  const dec = new IncrementalUtf8Decoder();
  const gen = [];
  const t1 = Date.now();
  for (let i = 0; i < maxTokens; i++) {
    let best = 0;
    for (let k = 1; k < logits.length; k++) if (logits[k] > logits[best]) best = k;
    if (best === 0) { console.error("[stop] end-of-document"); break; }
    gen.push(best);
    logits = model.forward(best, state);
  }
  console.error(`[decode] ${gen.length} tok in ${((Date.now() - t1) / 1000).toFixed(2)}s`);

  console.log(JSON.stringify({ ids: gen, text: dec.push(tok.decodeBytes(gen)) }));
}

main().catch((e) => { console.error(e); process.exit(1); });
