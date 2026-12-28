#!/usr/bin/env python3
"""Gradio entrypoint for the sow-ternary chat Space — one model, CPU, streaming.

The Space is the multi-turn terminal chat (engines/sow_ternary/sow_ternary_chat_session.py)
behind a web UI,
so what it serves is the *deployed* ternary model: 72 backbone matrices fake-quantized to
{-1,0,+1} and int8 activations, exactly as in QAT.

Two things shape the design and neither is cosmetic:

  * **The recurrence is the conversation.** An RNN carries the whole history in a
    fixed-size state, so a turn costs the same at turn 20 as at turn 1 — only the new
    "User: ...\n\nAssistant:" line is fed. That state lives in a per-session `gr.State`,
    never in a module global: two visitors sharing one state would read each other's
    conversation. It also means the chat transcript on screen is a *display* of what the
    state already absorbed, not the input — editing it would not rewind the model.
  * **Replies stop on a string, not on a token.** The SFT checkpoints answer and then
    hallucinate the user's next turn, so generation is cut at "\nUser:" and the state is
    rolled back to just before the model started writing it. `sow_ternary_chat_session`
    already
    solves this; its helpers are imported rather than re-implemented, so the Space and the
    CLI cannot drift apart on stop handling.

The checkpoint is fetched from the relay repo at startup instead of being committed here:
the relay is re-pushed every time a Kaggle session finishes one, so a restarted Space
picks up the newest weights with no rebuild, and the Space repo stays small.
"""
import os
import sys
import time
import codecs
import threading

import torch
import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sow_ternary_infer import SowTernaryRNN, get_tokenizer, sample          # noqa: E402
from sow_ternary_packed_io import load_any                                  # noqa: E402
from sow_ternary_chat_session import (apply_rep_penalty, clone_state,  # noqa: E402
                                      ends_partial, has_stop)

RELAY_REPO = os.environ.get("SOW_RELAY_REPO", "tritueviet/sow-ternary-mini-sft-relay")
RELAY_FILE = os.environ.get("SOW_RELAY_FILE", "sow-ternary-final.pth")

# cpu-basic is 2 vCPU and the queue serves one turn at a time, so the decode may as well
# have both. A second concurrent turn would halve each one instead of adding throughput.
torch.set_num_threads(int(os.environ.get("SOW_THREADS", "2")))

THINK_OPEN = " <think"      # primed into the prompt; the model writes the '>' itself
THINK_CLOSE = "</think>"


def resolve_weights():
    """Local file if one was mounted, else the newest checkpoint on the relay repo."""
    local = os.environ.get("SOW_WEIGHTS")
    if local:
        print(f"[weights] using SOW_WEIGHTS={local}", flush=True)
        return local
    from huggingface_hub import hf_hub_download
    print(f"[weights] downloading {RELAY_REPO}/{RELAY_FILE} ...", flush=True)
    t0 = time.time()
    path = hf_hub_download(RELAY_REPO, RELAY_FILE)
    print(f"[weights] {path} in {time.time()-t0:.1f}s", flush=True)
    return path


print("[space] starting", flush=True)
_t0 = time.time()
WEIGHTS = resolve_weights()
_sd, _already_ternary = load_any(WEIGHTS)
MODEL = SowTernaryRNN(_sd, "cpu", bitnet=True, already_ternary=_already_ternary)
N_PARAMS = sum(v.numel() for v in _sd.values())
del _sd
TOK = get_tokenizer()
ARCH = (f"{N_PARAMS/1e6:.1f}M params · {MODEL.n_layer}L d{MODEL.n_embd} "
        f"{MODEL.n_head}h · vocab {MODEL.vocab_size}")
print(f"[space] ready in {time.time()-_t0:.1f}s — {ARCH}", flush=True)

# One model object, many sessions. forward() only reads self.z, so concurrent turns are
# safe, but on 2 vCPU they would just fight over the cores — the queue below serialises.
GEN_LOCK = threading.Lock()


def new_session():
    return {"state": MODEL.new_state(), "fresh": True, "turns": 0}


def split_think(text, think):
    """Generated text -> (thinking, answer). Everything is thinking until </think>.

    The *tag* decides, not the checkbox. With think mode off the prompt is not primed, but
    the SFT checkpoint opens a `<think>` block on its own anyway — and a bare `<think>` in
    a chat bubble is markdown, so the browser parses it as an unknown HTML tag and renders
    nothing at all until it closes. That looks exactly like broken streaming: no tokens for
    the whole thinking block, then the answer appearing in one go.
    """
    body = text.lstrip()
    opened = think
    if body.startswith(THINK_OPEN.strip()):        # the model wrote '<think' itself
        body = body[len(THINK_OPEN.strip()):]
        opened = True
    if opened and body.startswith(">"):            # the bracket closing a primed '<think'
        body = body[1:]
    if not opened:
        # Mid-stream the text can be a prefix of the tag ('<', '<th'); holding it back for
        # a token or two beats flashing a broken tag into the transcript.
        return ("", "") if THINK_OPEN.strip().startswith(body) and body else ("", text)
    if THINK_CLOSE in body:
        i = body.index(THINK_CLOSE)
        return body[:i].strip(), body[i + len(THINK_CLOSE):].lstrip()
    return body.strip(), ""


@torch.no_grad()
def run_turn(sess, user_text, think, max_tokens, temperature, top_p, rep_penalty):
    """Feed one turn into the session state and yield (thinking, answer, status) as it decodes.

    Mirrors sow_ternary_chat_session.Chat.turn: same prompt template, same stop-string
    rollback,
    same repetition penalty window.
    """
    head = "" if sess["fresh"] else "\n\n"
    head += f"User: {user_text}\n\nAssistant:"
    if think:
        head += THINK_OPEN

    t0 = time.time()
    logits = None
    ids = TOK.encode(head)
    for t in ids:
        logits, sess["state"] = MODEL.forward(t, sess["state"])
    prefill_s = time.time() - t0
    sess["fresh"] = False

    dec = codecs.getincrementaldecoder("utf-8")()
    text, gen = "", []
    clean = None                      # (state, len(text)) captured before a partial stop
    stop_reason = "max_tokens"
    last_push = 0.0

    t1 = time.time()
    for _ in range(int(max_tokens)):
        nxt = sample(apply_rep_penalty(logits, gen[-256:], rep_penalty),
                     temperature, top_p)
        if nxt == 0:
            stop_reason = "end-of-document"
            break
        chunk = dec.decode(TOK.idx2token[nxt])
        # Snapshot before forwarding: if this turns out to be the start of "\nUser:", the
        # state has to go back to before the model began it, or the next turn inherits
        # half a user line it never finished.
        if clean is None and ends_partial(text + chunk):
            clean = (clone_state(sess["state"]), len(text))
        logits, sess["state"] = MODEL.forward(nxt, sess["state"])
        gen.append(nxt)
        text += chunk

        if has_stop(text):
            stop_reason = "stop string"
            if clean is not None:
                sess["state"], cut = clean[0], clean[1]
                text = text[:cut]
            break
        if not ends_partial(text):
            clean = None
            now = time.time()
            if now - last_push > 0.08:          # ~12 UI frames/s is plenty and costs little
                last_push = now
                thinking, answer = split_think(text, think)
                yield thinking, answer, f"⏳ {len(gen)} tok · {len(gen)/(now-t1+1e-9):.1f} tok/s"

    decode_s = time.time() - t1
    sess["turns"] += 1
    thinking, answer = split_think(text.strip(), think)
    rate = len(gen) / decode_s if decode_s > 0 else 0.0
    status = (f"✅ {len(gen)} tok trong {decode_s:.1f}s · {rate:.1f} tok/s · "
              f"prompt {len(ids)} tok / {prefill_s:.1f}s · {stop_reason} · "
              f"lượt {sess['turns']} trên cùng một state")
    if thinking and not answer:
        status += " · ⚠️ `</think>` chưa đóng — tăng max tokens"
    yield thinking, answer, status


def respond(message, history, sess, think, max_tokens, temperature, top_p, rep_penalty):
    """Gradio callback: stream one turn into the transcript."""
    message = (message or "").strip()
    if not message:
        yield history, sess, "", ""
        return
    if sess is None:
        sess = new_session()

    history = list(history) + [{"role": "user", "content": message}]
    yield history, sess, "", "⏳ đang nạp prompt…"

    def frame(thinking, answer, streaming):
        msgs = []
        if thinking:
            meta = {"title": "💭 suy nghĩ"}
            if not streaming:
                meta["title"] = "💭 suy nghĩ (đã xong)"
            msgs.append({"role": "assistant", "content": thinking, "metadata": meta})
        if answer or not msgs:
            msgs.append({"role": "assistant", "content": answer})
        return history + msgs

    try:
        with GEN_LOCK:
            out = ("", "", "")
            for thinking, answer, status in run_turn(sess, message, think, max_tokens,
                                                     temperature, top_p, rep_penalty):
                out = (thinking, answer, status)
                yield frame(thinking, answer, True), sess, "", status
        yield frame(out[0], out[1], False), sess, "", out[2]
    except Exception as e:                       # a broken turn must not kill the session
        sess = new_session()
        yield (history + [{"role": "assistant",
                           "content": f"⚠️ **{type(e).__name__}:** {e}\n\n"
                                      "State đã được tạo lại — hội thoại bắt đầu lại từ đầu."}],
               sess, "", f"⚠️ {type(e).__name__}: {e}")


def reset():
    return [], new_session(), "", "🧹 state mới — model không còn nhớ gì."


INTRO = """# 💬 SOW Chat

**Trả lời tốt nhất ở:** 🪪 câu nhận diện · 🌿 công dụng sức khỏe / thảo dược ·
💡 lời khuyên & kỹ năng sống · ✍️ văn phong sáng tạo (thơ, kể chuyện).

**Điểm khác một chat LLM thường:** state hồi quy được **giữ giữa các lượt**, nên lượt 20 tốn
đúng bằng lượt 1 (không có context dài ra để prefill lại). Đổi lại, khung chat ở dưới chỉ là
*bản hiển thị* của những gì state đã hấp thụ — sửa lại lịch sử không tua ngược được model.
Muốn model quên hết thì bấm **Xoá hội thoại**.
"""

# Same warm palette as deploy/space/app.py (ZeroGPU) and deploy/space-static — terracotta
# accent, Fraunces headings — so the three chat fronts read as one product.
THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.orange,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
)
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&display=swap');
h1, .prose h1, .prose h2 { font-family: 'Fraunces', serif !important; }
"""

# [prompt, temperature, top_p, max new tokens, think] — the columns are wired to the
# generation controls below, so clicking a row loads the parameters it was tuned with,
# not just the question. Same wording/params as deploy/space/app.py's ChatInterface
# examples, extended with the same 🧠 thinking rows so this front doesn't lag the
# ZeroGPU one on coverage — kept in sync by hand, no shared source between the two.
EXAMPLES = [
    # 🪪 Nhận diện
    ["Bạn là ai?", 0.5, 0.9, 10240, False],
    ["Bạn tên là gì?", 0.5, 0.9, 10240, False],
    ["Ai đã tạo ra bạn?", 0.5, 0.9, 10240, False],
    ["Bạn có thể làm gì?", 0.6, 0.9, 10240, False],
    # 🌿 Công dụng sức khỏe / thảo dược
    ["Trà gừng mật ong có tác dụng gì?", 0.5, 0.9, 10240, False],
    ["Ăn tỏi sống có lợi ích gì cho sức khỏe?", 0.5, 0.9, 10240, False],
    ["Gừng có tác dụng gì đối với sức khỏe?", 0.5, 0.9, 10240, False],
    ["Uống nước ấm mỗi sáng có lợi ích gì?", 0.5, 0.9, 10240, False],
    ["Ăn nhiều rau xanh có tốt không?", 0.5, 0.9, 10240, False],
    ["Làm sao để ngủ ngon hơn?", 0.5, 0.9, 10240, False],
    ["Lợi ích của việc tập thể dục mỗi ngày là gì?", 0.5, 0.9, 10240, False],
    # 💡 Lời khuyên / kỹ năng sống
    ["Cho tôi vài lời khuyên để học tập hiệu quả.", 0.6, 0.9, 10240, False],
    ["Làm thế nào để quản lý thời gian hiệu quả?", 0.6, 0.9, 10240, False],
    ["Làm thế nào để có một cuộc sống hạnh phúc?", 0.6, 0.9, 10240, False],
    ["Cách giữ tinh thần lạc quan trong cuộc sống?", 0.6, 0.9, 10240, False],
    # ✍️ Sáng tạo
    ["Viết một đoạn thơ ngắn về biển.", 0.9, 0.95, 10240, False],
    ["Kể một câu chuyện ngắn có bài học đạo đức.", 0.7, 0.9, 10240, False],
    # 🧠 Suy luận (thinking)
    ["3 + 4 bằng bao nhiêu?", 0.3, 0.9, 10240, True],
    ["6 chia 2 bằng mấy?", 0.3, 0.9, 10240, True],
    ["4 x 2 = ?", 0.3, 0.9, 10240, True],
]

with gr.Blocks(title="sow-ternary chat", fill_height=True, theme=THEME, css=CSS) as demo:
    gr.Markdown(INTRO)

    session = gr.State(value=None)
    chatbot = gr.Chatbot(type="messages", height=460, label="Hội thoại",
                         show_copy_button=True, resizable=True)
    status = gr.Markdown("")

    with gr.Row():
        box = gr.Textbox(scale=8, lines=1, autofocus=True, show_label=False,
                         placeholder="Nhập câu hỏi rồi Enter…")
        send = gr.Button("Gửi", variant="primary", scale=1)
        clear = gr.Button("Xoá hội thoại", scale=1)

    with gr.Accordion("Tham số sinh", open=True):
        think = gr.Checkbox(value=True, label="think mode",
                            info="Mồi câu trả lời bằng `<think` để model tự viết phần suy nghĩ. "
                                 "Tokenizer không có token riêng cho thẻ này — nó là cặp BPE "
                                 "` <` + `think`, đúng như trong data train.")
        max_tokens = gr.Slider(64, 10240, value=800, step=32, label="max new tokens")
        temperature = gr.Slider(0.0, 2.0, value=0.7, step=0.05, label="temperature (0 = greedy)")
        top_p = gr.Slider(0.0, 1.0, value=0.9, step=0.05, label="top_p")
        rep_penalty = gr.Slider(1.0, 1.5, value=1.0, step=0.01, label="repetition penalty",
                                info="Hạ logit của token vừa dùng trong 256 token gần nhất. "
                                     "1.0 = tắt; thử 1.1–1.2 khi câu trả lời lặp vòng.")

    gr.Examples(examples=EXAMPLES, label="Prompt mẫu (kèm tham số)",
                inputs=[box, temperature, top_p, max_tokens, think])

    params = [session, think, max_tokens, temperature, top_p, rep_penalty]
    outputs = [chatbot, session, box, status]
    box.submit(respond, [box, chatbot] + params, outputs)
    send.click(respond, [box, chatbot] + params, outputs)
    clear.click(reset, outputs=outputs)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
