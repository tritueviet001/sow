#!/usr/bin/env python3
"""Chat Space for a model developed by tritueviet (https://huggingface.co/tritueviet).

On Hugging Face ZeroGPU the model is placed on CUDA at import time (a PyTorch
CUDA-emulation layer makes this valid before a real GPU is attached — see
https://huggingface.co/docs/hub/spaces-zerogpu) and the real GPU is granted only
inside the @spaces.GPU-decorated generator.

Each turn is answered from a fresh state, so nothing from an earlier prompt
carries over. The UI exposes the sampling knobs (temperature / top-p / max
tokens) and a "thinking" switch that makes the model reason before answering.

The engine ternarizes the backbone once at load and int8-quantizes its inputs per
step, which is what the model was trained as (b1.58 QAT) — the fp32 master weights
in the checkpoint are the optimizer's copy, and running them raw emits noise.
"""
import os
import sys

import gradio as gr
import torch
from huggingface_hub import hf_hub_download

# spaces provides the @spaces.GPU decorator on ZeroGPU; it is a no-op elsewhere
# (e.g. the CPU Docker image), so importing it is always safe.
import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine")
# The engine modules import their siblings by bare name and expect a tokenizer/
# directory next to themselves, which is how they run standalone.
sys.path.insert(0, ENGINE)

from sow_ternary_infer import SowTernaryRNN, get_tokenizer, load_state_dict, sample  # noqa: E402

# Where to pull the weights from. Overridable via Space variables so the source
# stays generic.
MODEL_REPO = os.environ.get("SOW_MODEL_REPO", "tritueviet/sow-ternary-mini-identity-relay")
WEIGHTS_FILE = os.environ.get("SOW_WEIGHTS_FILE", "sow-ternary-final.pth")

# The model opening another turn = its reply is over.
STOP = "\n\nUser:"

# On ZeroGPU torch.cuda.is_available() is True under the emulation layer, so the
# model lands on CUDA at import as the docs recommend; on a plain CPU box it
# stays on CPU and the same code path just runs slower.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[init] loading weights on {DEVICE}")
_weights = hf_hub_download(MODEL_REPO, WEIGHTS_FILE)
_sd = load_state_dict(_weights)
MODEL = SowTernaryRNN(_sd, DEVICE)
TOK = get_tokenizer()
print(f"[init] ready — {sum(v.numel() for v in _sd.values()) / 1e6:.0f}M params, "
      f"{MODEL.n_ternary} backbone matrices ternarized")
del _sd

THINK_TITLE = "🧠 Suy luận"


def _render(text: str, thinking: bool):
    """Turn the running completion into what the chat should show right now.

    Without thinking it is just the streamed text. With thinking the model
    writes a `<think> … </think>` block first; we peel it into a collapsible
    reasoning panel and show the answer separately once the block closes.
    """
    if not thinking:
        return text
    gt = text.find(">")
    inner = text[gt + 1:] if gt != -1 else ""
    if "</think>" in inner:
        thought, _, answer = inner.partition("</think>")
        msgs = []
        if thought.strip():
            msgs.append(gr.ChatMessage(role="assistant", content=thought.strip(),
                                       metadata={"title": THINK_TITLE}))
        msgs.append(gr.ChatMessage(role="assistant", content=answer.lstrip()))
        return msgs
    # still inside the (not yet closed) think block
    return [gr.ChatMessage(role="assistant", content=inner.strip(),
                           metadata={"title": "🧠 Đang suy luận…"})]


def _gpu_duration(message, history, temperature, top_p, max_tokens, thinking):
    """Ask ZeroGPU for time proportional to how many tokens we may generate, so a
    long answer isn't cut off mid-stream by the GPU time limit (~25 tok/s → add a
    small prefill margin, capped so quota can't be drained by one call)."""
    return int(min(300, 20 + int(max_tokens) / 25))


@spaces.GPU(duration=_gpu_duration)
def respond(message, history, temperature, top_p, max_tokens, thinking):
    """Stream one self-contained reply. `history` is ignored on purpose — every
    prompt is answered from a fresh state."""
    message = (message or "").strip()
    if not message:
        yield ""
        return

    opener = " <think" if thinking else ""
    ids = TOK.encode(f"User: {message}\n\nAssistant:{opener}")

    state = MODEL.new_state()
    logits = None
    with torch.no_grad():
        for t in ids:
            logits, state = MODEL.forward(t, state)

        text = "<think" if thinking else ""
        buf = b""
        for _ in range(int(max_tokens)):
            nxt = sample(logits, temperature=float(temperature), top_p=float(top_p))
            if nxt == 0:  # the model considers the reply finished
                break
            buf += TOK.decodeBytes([nxt])
            logits, state = MODEL.forward(nxt, state)
            # Hold partial UTF-8 (Vietnamese is multi-byte) until it decodes.
            try:
                text += buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            buf = b""
            if text.endswith(STOP):  # the model opened the next turn — stop
                text = text[:-len(STOP)]
                break
            yield _render(text, thinking)

    yield _render(text, thinking)


DESCRIPTION = """
**Trả lời tốt nhất ở:** 🪪 câu nhận diện · 🌿 công dụng sức khỏe / thảo dược ·
💡 lời khuyên & kỹ năng sống · ✍️ văn phong sáng tạo (thơ, kể chuyện).

- Mở **⚙️ Tham số** để chỉnh *temperature*, *top-p*, *số token tối đa*.
- Bật **Chế độ suy luận (thinking)** để model lập luận trước khi trả lời.
"""

# Warm "editorial" palette shared in spirit with the static WebGPU Space
# (deploy/space-static) — terracotta accent, warm neutrals, Fraunces for headings so the
# three chat fronts (ZeroGPU, Docker, static) read as one product instead of three demos.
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

temperature = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature",
                        info="Cao hơn = ngẫu nhiên/sáng tạo hơn")
top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p",
                  info="Nucleus sampling — giữ khối xác suất tích lũy tới p")
max_tokens = gr.Slider(1024, 32768, value=10240, step=1024, label="Max new tokens",
                       info="Đặt lớn để câu trả lời được đầy đủ (nhất là khi bật suy luận)")
thinking = gr.Checkbox(value=False, label="Chế độ suy luận (thinking)",
                       info="Để model lập luận trước khi trả lời")

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="💬 SOW Chat",
    description=DESCRIPTION,
    theme=THEME,
    css=CSS,
    additional_inputs=[temperature, top_p, max_tokens, thinking],
    additional_inputs_accordion=gr.Accordion("⚙️ Tham số", open=False),
    # Các câu đã test cho kết quả tốt, gom theo thế mạnh của model.
    examples=[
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
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
