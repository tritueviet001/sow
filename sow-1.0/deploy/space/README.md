---
title: SOW Chat
emoji: 💬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Chat với model của tritueviet
---

# 💬 SOW Chat

Trò chuyện với một model được phát triển bởi **[tritueviet](https://huggingface.co/tritueviet)**.

## Model trả lời tốt nhất ở

- 🪪 **Câu nhận diện** — *bạn là ai, tên gì, ai tạo ra bạn…*
- 🌿 **Công dụng sức khỏe / thảo dược** — *gừng, tỏi, mật ong, nước ấm, rau xanh, ngủ ngon…*
- 💡 **Lời khuyên & kỹ năng sống** — *học tập, quản lý thời gian, sống hạnh phúc, giữ lạc quan…*
- ✍️ **Văn phong sáng tạo** — *thơ, kể chuyện có bài học đạo đức.*

## Tính năng

- **Chỉnh tham số**: `temperature`, `top-p`, `max new tokens` (accordion **⚙️ Tham số**).
- **Chế độ suy luận (thinking)**: bật để model lập luận trước khi trả lời; phần suy luận
  hiển thị trong panel gập riêng.

Space chạy trên **ZeroGPU** (Gradio SDK) — GPU chỉ được cấp khi có yêu cầu sinh văn bản.
