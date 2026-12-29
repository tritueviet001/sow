// UI wiring — mirrors deploy/space/app.py's respond()/_render(): same prompt template,
// same stop string, same <think>...</think> panel split. The only real difference is
// that generation runs entirely in this tab via WebGPU instead of on a server.
import { parseWeights } from "./format.js";
import { loadTokenizer, IncrementalUtf8Decoder } from "./tokenizer.js";
import { sample } from "./sampler.js";
import { requestGpuDevice } from "./gpu.js";
import { buildFusedModel } from "./fused.js";

const qs = new URLSearchParams(location.search);
const WEIGHTS_URL = qs.get("weights") ||
  "https://huggingface.co/tritueviet/sow-ternary-mini-sft-211/resolve/main/sow-ternary-web.bin";
const VOCAB_URL = qs.get("vocab") ||
  "https://huggingface.co/tritueviet/sow-ternary-mini-sft-211/resolve/main/sow_vocab.json";

const STOP = "\n\nUser:";
const THINK_TITLE = "🧠 Suy luận";
const THINK_TOKEN_BUDGET = 128;

const el = {
  status: document.getElementById("status"),
  engine: document.getElementById("engine"),
  dot: document.getElementById("dot"),
  loadbar: document.getElementById("loadbar"),
  progressFill: document.getElementById("progressFill"),
  chat: document.getElementById("chat"),
  form: document.getElementById("composer"),
  input: document.getElementById("input"),
  send: document.getElementById("send"),
  temperature: document.getElementById("temperature"),
  temperatureOut: document.getElementById("temperature-out"),
  topP: document.getElementById("top-p"),
  topPOut: document.getElementById("top-p-out"),
  maxTokens: document.getElementById("max-tokens"),
  maxTokensOut: document.getElementById("max-tokens-out"),
  thinking: document.getElementById("thinking"),
  examples: document.getElementById("examples"),
};

// Keep each range input's <output> readout live, and format to the precision its
// own step implies (2 decimals for the 0.05-step sliders, integer for max-tokens).
for (const [input, out, digits] of [
  [el.temperature, el.temperatureOut, 2],
  [el.topP, el.topPOut, 2],
  [el.maxTokens, el.maxTokensOut, 0],
]) {
  const render = () => { out.textContent = Number(input.value).toFixed(digits); };
  input.addEventListener("input", render);
  render();
}

let model = null, tok = null, generating = false;

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`tải ${url} lỗi: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length") || 0);
  if (!res.body || !total) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const buf = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  return buf.buffer;
}

async function init() {
  try {
    el.status.textContent = "xin quyền WebGPU…";
    const device = await requestGpuDevice();

    el.status.textContent = "đang tải model…";
    const weightsBuf = await fetchWithProgress(WEIGHTS_URL, (loaded, total) => {
      el.progressFill.style.width = `${(loaded / total) * 100}%`;
      el.status.textContent = `đang tải model (${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB)`;
    });
    el.status.textContent = "dựng buffer GPU…";
    const w = parseWeights(weightsBuf);
    // The engine creates every pipeline, buffer and binding up front. A device limit this
    // model exceeds (workgroup size, per-binding size) shows up here as a validation error
    // instead of a run that quietly produces nothing, so surface it rather than swallow it.
    device.pushErrorScope("validation");
    model = buildFusedModel(device, w);
    const buildErr = await device.popErrorScope();
    if (buildErr) {
      throw new Error(`GPU từ chối dựng model: ${String(buildErr.message).split("\n")[0]}`);
    }
    window.__debug = { model, w }; // dev-only hook for tools/verify_cpu.mjs-style checks in-page

    el.status.textContent = "tải tokenizer…";
    tok = await loadTokenizer(VOCAB_URL);
    window.__debug.tok = tok;

    el.loadbar.hidden = true;
    el.dot.className = "dot ready";
    el.status.textContent = "WebGPU sẵn sàng";
    el.send.disabled = false;
    el.input.disabled = false;
    el.input.focus();
  } catch (err) {
    el.dot.className = "dot error";
    el.engine.classList.add("has-error");
    el.status.textContent = `lỗi: ${err.message}`;
    console.error(err);
  }
}

function addMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  el.chat.appendChild(div);
  el.chat.scrollTop = el.chat.scrollHeight;
  return div;
}

function addThinkPanel() {
  const details = document.createElement("details");
  details.className = "think";
  const summary = document.createElement("summary");
  summary.textContent = THINK_TITLE;
  const body = document.createElement("div");
  body.className = "think-body";
  details.append(summary, body);
  // Expanded from the start: with thinking mode on by default the reasoning is the part
  // worth watching stream, and an <details> without `open` renders collapsed (and shows the
  // ▸ marker instead of ▾). Still a plain <details>, so clicking the summary collapses it.
  details.open = true;
  el.chat.appendChild(details);
  return body;
}

// Splits the running completion into {thought, answer, closed} the same way _render()
// in deploy/space/app.py does: the reply is primed with "<think" (no closing '>'), so
// everything after the first '>' is "inner", and inner is cut at "</think>" once it
// appears.
function splitThink(text) {
  const gt = text.indexOf(">");
  const inner = gt !== -1 ? text.slice(gt + 1) : "";
  const closeIdx = inner.indexOf("</think>");
  if (closeIdx === -1) return { thought: inner, answer: "", closed: false };
  return { thought: inner.slice(0, closeIdx), answer: inner.slice(closeIdx + "</think>".length).replace(/^\s+/, ""), closed: true };
}

async function respond(userText) {
  const temperature = parseFloat(el.temperature.value);
  const topP = parseFloat(el.topP.value);
  const maxTokens = parseInt(el.maxTokens.value, 10);
  const thinking = el.thinking.checked;

  const opener = thinking ? " <think" : "";
  const ids = tok.encode(`User: ${userText}\n\nAssistant:${opener}`);
  const closeThinkIds = thinking ? tok.encode("</think>") : [];
  const thinkBudget = Math.min(THINK_TOKEN_BUDGET,
    Math.max(16, maxTokens - closeThinkIds.length - 32));

  const state = model.newState();
  let logits = null;
  for (const t of ids) logits = await model.forward(t, state);

  let text = thinking ? "<think" : "";
  const dec = new IncrementalUtf8Decoder();
  let answerDiv = thinking ? null : addMessage("assistant", "");
  let thinkBody = thinking ? addThinkPanel() : null;
  const genIds = []; // exposed on window for numeric verification against the Python/CPU-JS engines
  let generatedTokens = 0;
  let thinkTokens = 0;

  while (generatedTokens < maxTokens) {
    const nxt = sample(logits, temperature, topP);
    if (nxt === 0) break;
    genIds.push(nxt);
    generatedTokens++;
    const piece = dec.push(tok.idx2token.get(nxt));
    if (piece) text += piece;
    logits = await model.forward(nxt, state);
    const stopped = text.endsWith(STOP);
    if (stopped) text = text.slice(0, -STOP.length);

    if (thinking) {
      let parsed = splitThink(text);
      if (!parsed.closed && !stopped) {
        thinkTokens++;
        if (thinkTokens >= thinkBudget) {
          // Close an overlong thought in the token stream as well as in the UI, so the
          // model conditions its remaining budget on the answer phase.
          for (const closeId of closeThinkIds) {
            if (generatedTokens >= maxTokens) break;
            genIds.push(closeId);
            generatedTokens++;
            const closePiece = dec.push(tok.idx2token.get(closeId));
            if (closePiece) text += closePiece;
            logits = await model.forward(closeId, state);
          }
          parsed = splitThink(text);
        }
      }
      const { thought, answer, closed } = parsed;
      thinkBody.textContent = thought.trim();
      if (closed && answer && !answerDiv) answerDiv = addMessage("assistant", "");
      if (answerDiv) answerDiv.textContent = answer;
    } else {
      answerDiv.textContent = text;
    }
    el.chat.scrollTop = el.chat.scrollHeight;
    if (stopped) break;
  }
  console.log("[verify] generated ids:", JSON.stringify(genIds));
}

el.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (generating) return;
  const text = el.input.value.trim();
  if (!text) return;
  el.input.value = "";
  addMessage("user", text);
  generating = true;
  el.send.disabled = true;
  try {
    await respond(text);
  } catch (err) {
    addMessage("assistant", `[lỗi] ${err.message}`);
    console.error(err);
  } finally {
    generating = false;
    el.send.disabled = false;
  }
});

// Same wording, grouping and per-example temperature/top-p/thinking as the examples in
// deploy/space/app.py's gr.ChatInterface(examples=[...]) — kept in sync by hand since
// this UI has no shared source with the Gradio one.
const EXAMPLE_GROUPS = [
  { title: "🪪 Nhận diện", temperature: 0.5, topP: 0.9, thinking: false, prompts: [
    "Bạn là ai?", "Bạn tên là gì?", "Ai đã tạo ra bạn?",
  ] },
  { title: "🪪 Nhận diện", temperature: 0.6, topP: 0.9, thinking: false, prompts: [
    "Bạn có thể làm gì?",
  ] },
  { title: "🌿 Sức khỏe / thảo dược", temperature: 0.5, topP: 0.9, thinking: false, prompts: [
    "Trà gừng mật ong có tác dụng gì?", "Ăn tỏi sống có lợi ích gì cho sức khỏe?",
    "Gừng có tác dụng gì đối với sức khỏe?", "Uống nước ấm mỗi sáng có lợi ích gì?",
    "Ăn nhiều rau xanh có tốt không?", "Làm sao để ngủ ngon hơn?",
    "Lợi ích của việc tập thể dục mỗi ngày là gì?",
  ] },
  { title: "💡 Lời khuyên & kỹ năng sống", temperature: 0.6, topP: 0.9, thinking: false, prompts: [
    "Cho tôi vài lời khuyên để học tập hiệu quả.", "Làm thế nào để quản lý thời gian hiệu quả?",
    "Làm thế nào để có một cuộc sống hạnh phúc?", "Cách giữ tinh thần lạc quan trong cuộc sống?",
  ] },
  { title: "✍️ Sáng tạo", temperature: 0.9, topP: 0.95, thinking: false, prompts: [
    "Viết một đoạn thơ ngắn về biển.",
  ] },
  { title: "✍️ Sáng tạo", temperature: 0.7, topP: 0.9, thinking: false, prompts: [
    "Kể một câu chuyện ngắn có bài học đạo đức.",
  ] },
  { title: "🧠 Suy luận (thinking)", temperature: 0.3, topP: 0.9, thinking: true, prompts: [
    "3 + 4 bằng bao nhiêu?", "6 chia 2 bằng mấy?", "4 x 2 = ?",
  ] },
];

// Merge groups that share a title (some carry different temperature/top-p per prompt in
// app.py) into one labeled section per category, one button per prompt.
const byTitle = new Map();
for (const g of EXAMPLE_GROUPS) {
  if (!byTitle.has(g.title)) byTitle.set(g.title, []);
  for (const prompt of g.prompts) {
    byTitle.get(g.title).push({ prompt, temperature: g.temperature, topP: g.topP, thinking: g.thinking });
  }
}

for (const [title, items] of byTitle) {
  const section = document.createElement("div");
  section.className = "example-group";
  const h3 = document.createElement("h3");
  h3.textContent = title;
  const row = document.createElement("div");
  row.className = "example-row";
  for (const { prompt, temperature, topP, thinking } of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = prompt;
    btn.addEventListener("click", () => {
      el.input.value = prompt;
      el.temperature.value = temperature; el.temperature.dispatchEvent(new Event("input"));
      el.topP.value = topP; el.topP.dispatchEvent(new Event("input"));
      el.thinking.checked = thinking;
      el.input.focus();
    });
    row.appendChild(btn);
  }
  section.append(h3, row);
  el.examples.appendChild(section);
}

init();
