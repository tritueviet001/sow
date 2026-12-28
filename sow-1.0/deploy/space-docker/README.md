---
title: sow-ternary chat
emoji: 💬
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Chat thu voi checkpoint SFT ternary cua sow-v1.1 tren CPU
---

# sow-ternary — chat Space (CPU, private)

Bản web của `engines/sow_ternary/sow_ternary_chat_session.py` trong repo **sow-v1.1**: cùng model, cùng
template prompt, cùng cách cắt câu trả lời — chỉ khác là gõ trong trình duyệt thay vì trong
terminal. Chạy trên `cpu-basic` (2 vCPU), không cần GPU.

Model được phục vụ là **bản deploy**, không phải master weights: 72 ma trận backbone bị
ternary hoá về {−1, 0, +1} (BitNet b1.58 QAT) và activation lượng tử hoá int8, đúng như lúc train.

## Checkpoint đến từ đâu

Space **không commit** file weights. Lúc khởi động nó tải `sow-ternary-final.pth` từ repo relay
`tritueviet/sow-ternary-mini-sft-relay` — chính repo mà mỗi session Kaggle đẩy checkpoint mới lên.
Hệ quả:

* Restart Space là lấy được checkpoint mới nhất, không cần rebuild, không cần push lại gì.
* Repo Space chỉ vài trăm KB thay vì 764 MB, và không dính git-lfs.
* Đổi lại, mỗi lần cold start phải tải lại ~764 MB (relay là repo public nên không cần token).

Muốn ghim một file cụ thể thì đặt biến môi trường trong Settings của Space:

| biến | mặc định | ý nghĩa |
|---|---|---|
| `SOW_RELAY_REPO` | `tritueviet/sow-ternary-mini-sft-relay` | repo chứa checkpoint |
| `SOW_RELAY_FILE` | `sow-ternary-final.pth` | file trong repo đó |
| `SOW_WEIGHTS` | *(trống)* | đường dẫn file local — đặt cái này thì bỏ qua hai cái trên |
| `SOW_THREADS` | `2` | số intra-op thread của torch |

## State hồi quy được giữ giữa các lượt

Đây là điểm khác một chat LLM thường và nó có thật trong kiến trúc chứ không phải lựa chọn UI:
RNN gói cả hội thoại vào một state kích thước cố định, nên **lượt 20 tốn đúng bằng lượt 1** —
không có context dài dần ra để prefill lại. Mỗi lượt chỉ nạp thêm đúng dòng
`User: ...\n\nAssistant:` mới.

Hai hệ quả cần biết khi test:

* Khung chat trên màn hình chỉ là **bản hiển thị** của những gì state đã hấp thụ. Sửa lại lịch sử
  không tua ngược được model — muốn model quên hết thì bấm **Xoá hội thoại**.
* State nằm trong `gr.State` của từng session, không phải biến global. Hai người vào cùng lúc
  không đọc được hội thoại của nhau.

## Vì sao phải cắt câu trả lời bằng chuỗi

Checkpoint SFT được train trên document nối nhiều lượt lại với nhau, nên trả lời xong nó viết
tiếp luôn lượt hỏi kế của user. Chờ token 0 (end-of-document) là chờ đến hết `max_tokens`. Space
cắt ở `\nUser:` và **tua state về trước** thời điểm model bắt đầu viết chuỗi đó — không tua thì
lượt sau thừa hưởng một dòng "User:" viết dở. Toàn bộ phần này import thẳng từ
`sow_ternary_chat_session.py` (`has_stop`, `ends_partial`, `clone_state`, `apply_rep_penalty`) nên Space
và CLI không thể lệch nhau về cách dừng.

## Think mode

Bật sẵn. Câu trả lời được mồi bằng ` <think` (thiếu dấu `>`, để model tự viết) — tokenizer không
có token riêng cho thẻ này, nó là cặp BPE ` <` + `think`, đúng như trong data train. Phần trước
`</think>` được gấp vào một khối "💭 suy nghĩ" thu gọn, phần sau là câu trả lời. Nếu `</think>`
không bao giờ đóng thì status báo và cần tăng `max new tokens`.

## Layout

```
app.py                    Gradio Blocks: chat streaming, 1 state/session (entrypoint)
Dockerfile                build của HF Spaces (Docker SDK), listen :7860
requirements.txt
sow_ternary_infer.py      engine RNN-mode + ternary/int8 fake-quant
sow_ternary_chat_session.py  template prompt, stop string, rollback state (dùng lại helper)
sow_ternary_packed_io.py  đọc cả .pth thường lẫn .pt 2-bit packed
sow_ternary_quant.py      weight_quant / activation_quant, dùng chung với trainer
tokenizer/                TRIE World tokenizer + vocab 65536
```

Mọi file `sow_ternary_*.py` và `tokenizer/` đều được **copy từ repo sow-v1.1 lúc push** bằng
`deploy/push_space.sh` — đừng sửa trực tiếp trên Hub, lần push sau sẽ ghi đè.

## Chạy local

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
SOW_WEIGHTS=../../data/checkpoints/sow-ternary-final.pth python3 app.py   # localhost:7860
```

## Push lại

Từ gốc repo sow-v1.1:

```bash
deploy/push_space.sh                               # tritueviet/sow-ternary-chat, private
SPACE=tritueviet/thu-nghiem deploy/push_space.sh   # đích khác
```

> **Tạo Space mới cần tài khoản trả phí.** Từ giữa 2026 HF trả **402** cho mọi Space
> Docker/Gradio tạo mới trên `cpu-basic` miễn phí: tài khoản cá nhân cần PRO, org cần
> Team/Enterprise. Chỉ có Space **static** là còn miễn phí, mà app này cần một process
> torch chạy phía server nên static không dùng được.
>
> **Đẩy vào Space đã tồn tại thì vẫn miễn phí** — đó là đường duy nhất không tốn tiền, và
> `push_space.sh` đi đúng đường đó khi `$SPACE` đã có sẵn. Không thì `Dockerfile` này chạy
> được ở bất cứ đâu nhận container (`docker run -p 7860:7860`).
