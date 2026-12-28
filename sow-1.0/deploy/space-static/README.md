---
title: SOW Chat WebGPU
emoji: 💬
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
short_description: Chat tritueviet, suy luận bằng WebGPU ngay trình duyệt
---

# 💬 SOW Chat (WebGPU, static Space)

Bản Space **không có server** cho model
[`tritueviet/sow-ternary-mini-identity-relay`](https://huggingface.co/tritueviet/sow-ternary-mini-identity-relay).
`deploy/space` (Gradio/ZeroGPU) và `deploy/space-docker` (Docker/CPU) đều cần một tiến
trình torch chạy phía server; bản này thay bằng một trang tĩnh (`sdk: static`, miễn phí,
không cần PRO) mà toàn bộ forward pass RWKV-7 + ternary dequant + tokenizer + sampling
chạy **thẳng trong trình duyệt người xem bằng WebGPU** — xem `js/fused.js`.

## Vì sao làm được: kiến trúc là RNN, không phải Transformer có KV-cache tăng dần

`sow_ternary_infer.py` chạy RWKV-7 ở "RNN mode": mỗi token chỉ cần state kích thước cố
định (không phải toàn bộ context), nên không có gì phải giữ phía server giữa các lượt —
đúng thứ một trang static có thể làm.

## Layout

```
index.html          chat UI (không build step, ES modules thuần)
js/format.js         đọc file nhị phân export (header JSON + ternary 2-bit / fp16)
js/tokenizer.js       port TRIE_TOKENIZER (engines/tokenizer/sow_tokenizer.py)
js/sampler.js          port sample() (top-p) trong sow_ternary_infer.py
js/model_cpu.js         forward pass tham chiếu, thuần JS — dùng để đối chiếu số học
                         với bản Python (tools/verify_cpu.mjs), KHÔNG phải đường chạy
                         chính của Space
js/gpu.js                WebGPU matvec kernels (ternary 2-bit + dense f32) dùng chung
                          bởi js/fused.js, cộng GpuBackbone.linear() làm công cụ debug
js/layer_layout.js         layout 1 buffer gộp mọi tensor nhỏ mỗi layer (norm, mix,
                            gate LoRA) — dùng chung bởi bên đóng gói (JS) và shader (WGSL)
js/fused.js                 forward pass thật của Space: TOÀN BỘ nằm trên GPU, một
                             command encoder duy nhất cho cả 12 layer + head mỗi token,
                             chỉ 1 lần đọc kết quả (logits) — xem comment đầu file để
                             biết lý do (73 round-trip GPU↔CPU/token ở bản đầu ăn hết
                             92% thời gian; số liệu đo trong comment)
js/chat.js                  wiring UI — template prompt, thinking mode, stop string,
                             giống hệt _render()/respond() trong deploy/space/app.py
tools/verify_cpu.mjs   (dev only) chạy model_cpu.js bằng Node, so token-id với
                       `python3 engines/sow_ternary/sow_ternary_infer.py --temperature 0`
```

## Weights lấy từ đâu

Space không commit weights. `js/chat.js` tải `sow-ternary-web.bin` + `sow_vocab.json`
thẳng từ repo model `tritueviet/sow-ternary-mini-identity-relay` lúc trang mở lên (2 file
này được sinh một lần bằng `deploy/export_web_weights.py` — xem docstring của script đó
để biết định dạng). Muốn trỏ vào bản khác thì thêm `?weights=...&vocab=...` vào URL.

## Giới hạn đã biết

- Cần trình duyệt hỗ trợ WebGPU (Chrome/Edge mới) — bản này **không có fallback CPU**,
  trình duyệt không hỗ trợ sẽ báo lỗi rõ ràng thay vì chạy chậm âm thầm.
- Chạy được cả trên GPU mobile (Adreno/Mali) — nơi `maxComputeInvocationsPerWorkgroup` chỉ
  256 thay vì 1024 như desktop. Ba thứ phải đổi để hợp với giới hạn đó: workgroup size lấy
  từ `device.limits` chứ không hardcode (shader `workgroup_size(1024)` là lỗi dựng pipeline,
  không phải chạy chậm), các vector C=768/HIDDEN=3072 đi bằng vòng lặp stride trong kernel,
  và `head.weight` (96 MiB fp16 → 192 MiB f32) chia thành 4 chunk vì mobile giới hạn 128 MiB
  mỗi storage binding. Bảng embedding cũng chỉ decode đúng 1 hàng mỗi token thay vì expand
  cả 192 MiB ra f32.
- File weights nặng ~230 MB (72 ma trận backbone ternary 2-bit + phần còn lại fp16) —
  tải một lần lúc mở trang, trình duyệt cache lại cho lần sau.
- Tốc độ hiện tại (AMD RX 580, đo bằng greedy decode): ~6.4 tok/s. Hai bước đã làm để
  tới đây: gộp 73 round-trip GPU↔CPU mỗi token xuống còn 1 (xem comment đầu `fused.js`),
  rồi phát hiện các kernel "glue" chạy 1 thread thay vì song song trên GPU chậm HƠN cả
  round-trip cũ (930 ms/token) — GPU không có cơ chế ẩn độ trễ khi chỉ 1 lane hoạt động.
  Muốn nhanh hơn nữa thì gộp bớt số lần `dispatchWorkgroups` mỗi layer (hiện ~11 lần/layer,
  mỗi lần có chi phí cố định dù nằm chung 1 submit).
