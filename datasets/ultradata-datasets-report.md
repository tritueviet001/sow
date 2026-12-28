# Báo cáo phân loại Dataset — UltraData (OpenBMB)

> Nguồn: <https://ultradata.openbmb.cn/datasets> — thống kê tại thời điểm truy cập.
> Nền tảng: **UltraData**, hệ thống quản trị dữ liệu hướng AGI của OpenBMB / Tsinghua NLP.

## 1. Tổng quan

Trang UltraData hiện công bố **21 dataset** (17 đã phát hành, 4 sắp ra mắt). Toàn bộ
dataset được quản lý theo **khung phân tầng dữ liệu L0–L4** (L0–L4 Tiered Data
Management Framework, arXiv:2602.09003), trong đó mỗi cấp tương ứng một mức độ
làm sạch / làm giàu dữ liệu cao hơn.

| Cấp | Tên | Định nghĩa | Công cụ xử lý | Giai đoạn training phù hợp |
|:---:|:---|:---|:---|:---|
| **L0** | Raw Data (dữ liệu thô) | Dữ liệu gốc PB-scale, chưa xử lý, nhiều nhiễu/trùng lặp | Thu thập, parse | Kho lưu trữ, **không** vào pipeline train |
| **L1** | Filtered Data (đã lọc) | Định dạng chuẩn, ít nhiễu, chất lượng ngữ nghĩa còn chênh lệch | Lọc heuristic, dedup | **Pre-training** quy mô lớn |
| **L2** | Selected Data (tinh chọn) | Giá trị cao, chủ đề rõ, logic mạch lạc, mật độ thông tin cao | Model chấm điểm, gán nhãn | **Decay / Mid-training** |
| **L3** | Refined Data (tổng hợp & tăng cường) | Cấu trúc cao, giàu tính giáo dục/suy luận (có thể còn ít hallucination) | Viết lại, tổng hợp, gán nhãn người | **Mid-training, SFT, RL** |
| **L4** | Organized Data (biên soạn) | Dữ liệu có cấu trúc, kiểm chứng được, truy xuất được | Biên soạn, kiểm chứng | **RAG**, knowledge index |

Ý tưởng cốt lõi: dữ liệu đi từ "chất lượng cao" → "dễ học hơn" (better learnability),
và mỗi giai đoạn huấn luyện (pre-train → decay → mid-train → SFT → RL) dùng một tầng
dữ liệu tương ứng.

## 2. Phân loại theo mục đích huấn luyện

Vì yêu cầu phân loại về *pretrain / SFT / DPO / …*, dưới đây là cách nhóm 21 dataset
theo **vai trò trong pipeline huấn luyện**:

| # | Nhóm (mục đích train) | Số lượng | Dataset |
|:--:|:---|:--:|:---|
| 1 | **Pre-training** (corpus thô/đã lọc/tinh chọn) | 13 | DCAD-2000, Ultra-FineWeb, Ultra-FineWeb-L1, UltraData-Math-L1, UltraData-Math-L2, UltraData-EssentialWeb*, UltraData-DCLM*, UltraData-Code, UltraX-Preview |
| 2 | **Pre-training dạng tổng hợp (L3 refined)** | 3 | Ultra-FineWeb-L3, UltraData-Math-L3, UltraWiki* |
| 3 | **SFT (supervised fine-tuning)** | 4 | UltraChat, UltraInteract_sft, UltraData-SFT-2605, UltraData-SFT-Agent-2609 |
| 4 | **Preference / DPO / Reward modeling** | 2 | UltraFeedback, UltraInteract_pair |
| 5 | **RL / RLVR (verifiable reward)** | 1 | UltraData-RL-2609 |
| 6 | **Knowledge graph / L4 (RAG & grounding)** | 2 | FactNet, UltraData-Arxiv* |

> `*` = dataset *sắp phát hành* (coming soon), chưa có số liệu chính thức.
> Một số dataset nằm giữa các nhóm (ví dụ Ultra-FineWeb-L3 là corpus pre-train nhưng
> ở định dạng Q&A/instruction; UltraData-SFT-2605 có chứa cả nhánh văn bản L3 dạng
> textbook/wiki). Phân loại dưới đây theo **mục đích sử dụng chính**.

### 2.1. Pre-training

**a) Text / web / đa ngôn ngữ**

- **DCAD-2000** — *L1*. Corpus đa ngôn ngữ từ Common Crawl (CC-MAIN-2024-46) + các
  dataset đa ngữ sẵn có. **2.282 ngôn ngữ, 46,72 TB, 8,63 tỷ tài liệu, ~16.753 tỷ token**.
  Phương pháp "làm sạch dữ liệu như bài toán phát hiện bất thường" (anomaly detection).
  arXiv:2502.11546 (NeurIPS 2025 D&B).
- **Ultra-FineWeb** — *L2*. Web corpus tiếng Anh (~1T token) + tiếng Trung (~120B token),
  lọc bằng classifier fastText. Bản v1.4 mở rộng lên **2,2T token**. Là dữ liệu pre-train
  lõi cho dòng MiniCPM4. arXiv:2505.05427.
- **Ultra-FineWeb-L1** — *L1*. Tầng lọc cơ bản từ Common Crawl (6 snapshot 2025), có
  main-text extraction (trafilatura 2.0), lọc ngôn ngữ, MinHash dedup…
  **1,3T+ token (~1,14 tỷ tài liệu)**.
- **UltraData-EssentialWeb** — *L2* (sắp ra mắt).
- **UltraData-DCLM** — *L2* (sắp ra mắt).

**b) Math**

- **UltraData-Math-L1** — *L1*. Web corpus toán, parser chuyên dụng (magic-html + w3m,
  chuẩn hóa công thức về LaTeX). **170,5B token / 85,6M tài liệu**.
- **UltraData-Math-L2** — *L2*. Bản tinh chọn chất lượng bằng embedding classifier.
  **33,7B token / 14,98M tài liệu** (bản *preview*).

**c) Code**

- **UltraData-Code** — *L2 + L3*. Pipeline code hoàn chỉnh L0→L3 từ ~192M repo GitHub.
  Bản phát hành: **L2 ~400B token** (11 ngôn ngữ lập trình, lọc "algorithmically relevant")
  và **L3 ~150B token** (tổng hợp bài tập lập trình từ code thật). Đây là dataset code
  pre-train, tăng mạnh EvalPlus / MultiPL-E.

**d) Làm sạch / tinh luyện dữ liệu pre-train**

- **UltraX-Preview** — *L1*. Framework "refinement" dữ liệu pre-train quy mô lớn bằng
  **function-calling** (model nhẹ dự đoán thao tác insert/delete/modify rồi thực thi
  xác định trên văn bản gốc). Dùng để nâng chất lượng corpus thô. arXiv:2607.08646.

### 2.2. Pre-training dạng tổng hợp (L3 refined / synthetic)

- **Ultra-FineWeb-L3** — *L3*. Xây từ Ultra-FineWeb, dùng MiniCPM4 + Qwen3 sinh
  **Q&A pair** và **multi-style rewriting** (bách khoa, giáo trình, blog, abstract).
  **400B+ token tiếng Anh + 200B+ token tiếng Trung**; dùng cho pha *decay* của MiniCPM5-1B.
- **UltraData-Math-L3** — *L3*. Tổng hợp Q&A, hội thoại nhiều lượt (teacher–student),
  viết lại đa phong cách, sinh giáo trình theo knowledge point. **88B token / 81,4M tài liệu**.
- **UltraWiki** — *L3* (sắp ra mắt).

### 2.3. SFT (Supervised Fine-Tuning)

- **UltraChat** — *L3*. Hội thoại đa lượt ~948,8K mẫu, sinh bởi 2 ChatGPT Turbo API
  (một đóng vai user, một đóng vai assistant). Dữ liệu instruction-tuning kinh điển.
  arXiv:2305.14233.
- **UltraInteract_sft** — *L3*. ~288,6K mẫu SFT cho suy luận phức tạp (Coding, Math CoT/PoT,
  Logic) có reasoning chain + tương tác môi trường + critique. arXiv:2404.02078.
- **UltraData-SFT-2605** — *L3*. Bộ SFT lõi (~**15.036.178 mẫu**: 6,48M *deep-thinking*
  + 8,55M *non-thinking*) cho các miền Math, Code, Knowledge, Chinese-general, IF,
  Multi-lang-Math, Multi-lang-Knowledge. Dùng để post-train MiniCPM5-1B-SFT, có pipeline
  quản trị 6 bước + decontamination.
- **UltraData-SFT-Agent-2609** — *L3*. ~**483.661 trajectory** Agent instruction-tuning
  cho MiniCPM5-2B: General-Agent (311K), Tool-Use (82,8K), Code-Agent (69,9K),
  Search-Agent (20K). Giữ đầy đủ tool calls, quan sát môi trường, lỗi và retry, có
  turn-level mask.

### 2.4. Preference learning / DPO / Reward modeling

Đây là nhóm dùng cho **DPO** hoặc huấn luyện **reward/critic model**:

- **UltraFeedback** — *L3*. Preference dataset quy mô lớn, chú thích chi tiết:
  **64K prompt → 256K response → 380K feedback**, đánh giá theo 4 phương diện
  (instruction-following, truthfulness, honesty, helpfulness) bởi GPT-4. Có thể tạo
  ~**1 triệu cặp so sánh** để train reward model → nguồn chuẩn cho DPO/RLHF. arXiv:2310.01377.
- **UltraInteract_pair** — *L3*. **219,5K cặp** (chosen/rejected) xây từ preference tree
  cho suy luận phức tạp → dùng trực tiếp cho **preference learning / DPO**. arXiv:2404.02078.

### 2.5. Reinforcement Learning (RL / RLVR)

- **UltraData-RL-2609** — *L3*. Bộ RL với **verifiable reward** cho post-training
  MiniCPM5-2B: **85.995 mẫu** gồm Math (32,4K), Code (23,7K), Long-Context (18K),
  Knowledge/STEM (11,9K). Mỗi mẫu có `ground_truth` kiểm chứng được (đáp án khớp /
  chạy test case). Là corpus của **JustRL II** (AIME 2025: 61 → 81 sau ~300 bước RL).

### 2.6. Knowledge graph / L4 (RAG & factual grounding)

- **FactNet** — *L4*. Knowledge graph đa ngôn ngữ tỷ lệ tỷ (billion-scale) từ Wikidata +
  Wikipedia, 3 tầng (FactStatement / FactSense / FactSynset) + quan hệ giữa synset
  (hypernym, causal, temporal…). Kèm 3 benchmark: KGC, MKQA, MFC. arXiv:2602.03417.
- **UltraData-Arxiv** — *L4* (sắp ra mắt).

## 3. Bảng tổng hợp toàn bộ dataset

| Dataset | Cấp | Nhóm train | Quy mô chính | Ngôn ngữ | License | Trang HF |
|:---|:--:|:---|:---|:---|:---|:---|
| DCAD-2000 | L1 | Pretrain | 16.753,60B token / 8,63B docs | Đa ngữ (2282) | — (xem HF) | [openbmb/DCAD-2000](https://huggingface.co/datasets/openbmb/DCAD-2000) |
| Ultra-FineWeb | L2 | Pretrain | 18.070,76B token / 1,29B docs | EN, ZH | Apache-2.0 | [openbmb/Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb) |
| Ultra-FineWeb-L1 | L1 | Pretrain | 1,3T+ token / 1,14B docs | EN | Apache-2.0 | [openbmb/Ultra-FineWeb-L1](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L1) |
| Ultra-FineWeb-L3 | L3 | Pretrain (synthetic) | 400B+ EN + 200B+ ZH token | EN, ZH | Apache-2.0 | [openbmb/Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3) |
| UltraData-Math-L1 | L1 | Pretrain (math) | 170,5B token / 85,6M docs | EN, ZH | Apache-2.0 | [openbmb/UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math) |
| UltraData-Math-L2 | L2 | Pretrain (math) | 33,7B token / 14,98M docs | EN, ZH | Apache-2.0 | [openbmb/UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math) |
| UltraData-Math-L3 | L3 | Pretrain (synthetic) | 88B token / 81,4M docs | EN, ZH | Apache-2.0 | [openbmb/UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math) |
| UltraData-Code | L2+L3 | Pretrain (code) | ~400B (L2) + ~150B (L3) token | EN, ZH | Apache-2.0 | [openbmb/UltraData-Code](https://huggingface.co/datasets/openbmb/UltraData-Code) |
| UltraX-Preview | L1 | Pretrain (refine) | 113,79M docs | EN, ZH | Apache-2.0 | [openbmb/UltraX-Preview](https://huggingface.co/datasets/openbmb/UltraX-Preview) |
| UltraChat | L3 | SFT | 948,8K mẫu | EN | MIT | [stingning/ultrachat](https://huggingface.co/datasets/stingning/ultrachat) |
| UltraInteract_sft | L3 | SFT | 288,6K mẫu | EN | MIT | [openbmb/UltraInteract_sft](https://huggingface.co/datasets/openbmb/UltraInteract_sft) |
| UltraData-SFT-2605 | L3 | SFT | 15.036.178 mẫu | EN, ZH, đa ngữ | Apache-2.0 | [openbmb/UltraData-SFT-2605](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605) |
| UltraData-SFT-Agent-2609 | L3 | SFT (Agent) | 483.661 trajectory | EN, ZH | Apache-2.0 | [openbmb/UltraData-SFT-Agent-2609](https://huggingface.co/datasets/openbmb/UltraData-SFT-Agent-2609) |
| UltraFeedback | L3 | Preference/DPO/RM | 64K prompt / 256K response / 380K feedback | EN | MIT | [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) |
| UltraInteract_pair | L3 | Preference/DPO | 219,5K cặp | EN | MIT | [openbmb/UltraInteract_pair](https://huggingface.co/datasets/openbmb/UltraInteract_pair) |
| UltraData-RL-2609 | L3 | RL / RLVR | 85.995 mẫu | EN, ZH | Apache-2.0 | [openbmb/UltraData-RL-2609](https://huggingface.co/datasets/openbmb/UltraData-RL-2609) |
| FactNet | L4 | Knowledge graph | Tỷ lệ tỷ fact | Đa ngữ | MIT | [openbmb/FactNet](https://huggingface.co/collections/openbmb/factnet) |
| UltraData-EssentialWeb | L2 | Pretrain | *sắp ra mắt* | — | — | — |
| UltraData-DCLM | L2 | Pretrain | *sắp ra mắt* | — | — | — |
| UltraWiki | L3 | Pretrain (synthetic) | *sắp ra mắt* | — | — | — |
| UltraData-Arxiv | L4 | Knowledge / L4 | *sắp ra mắt* | — | — | — |

## 4. Ghi chú & nguồn tham chiếu

- **Tài liệu khung phân tầng:** UltraData L0–L4 position paper — arXiv:2602.09003.
- **Thống kê tải (toàn nền tảng):** tổng >4,05 triệu lượt tải (gộp UltraData +
  HuggingFace + ModelScope), theo API `/api/dataset/stats` của trang.
- **Nhóm liên quan mật thiết đến các mô hình MiniCPM:**
  - Ultra-FineWeb (pre-train) → MiniCPM4.
  - Ultra-FineWeb-L1/L3 + UltraData-SFT-2605 (SFT) → MiniCPM5-1B.
  - UltraData-SFT-Agent-2609 (Agent SFT) + UltraData-RL-2609 (RL) → MiniCPM5-2B.
- **Preference/DPO:** hai dataset phù hợp nhất cho DPO là **UltraFeedback** (pairwise +
  feedback chi tiết, dùng cho reward model) và **UltraInteract_pair** (cặp chosen/rejected
  trực tiếp). Ngoài ra UltraFeedback còn được dùng phổ biến cho RLHF.
- **Tính "L" không đồng nghĩa "nhóm train":** ví dụ Ultra-FineWeb-L3 vừa là dữ liệu
  pre-train (định dạng L3) vừa mang cấu trúc Q&A/instruction; phân nhóm ở mục 2 là theo
  mục đích sử dụng chính.

## 5. Chọn Pre-training thường hay Pre-training tổng hợp L3?

**Kết luận ngắn: dùng cả hai, ở hai giai đoạn khác nhau — không chọn một trong hai.**

| | Pre-training thường (L1/L2) | Pre-training tổng hợp L3 |
|:---|:---|:---|
| Vai trò | Xây nền: ngôn ngữ, kiến thức thế giới, phân bố đa dạng | Làm dữ liệu "dễ học hơn": Q&A, suy luận có bước, đa phong cách |
| Khối lượng | Rất lớn (hàng nghìn tỷ token), chiếm **~85–95%** token | Nhỏ hơn, dùng ở **pha cuối (decay/mid-training)** |
| Ưu điểm | Phủ rộng, ít hallucination, nền tảng vững | Mật độ thông tin + tính suy luận cao, tăng điểm reasoning/benchmark |
| Rủi ro | Mật độ thông tin thấp, tín hiệu khai báo đơn điệu | Hallucination, đồng nhất phong cách, "model collapse", quên kiến thức thật nếu lấn át |
| Dùng khi nào | Luôn — đây là nền tảng bắt buộc | Pha decay; hoặc khi compute ít / model nhỏ / cần hiệu quả mỗi token |

**Recipe chuẩn (theo chính các dataset này):**
1. Bulk pre-train (~80–90% token): L1/L2 — web + code + math.
2. Decay / mid-training (pha cuối): trộn L3 để đẩy reasoning — MiniCPM5-1B dùng
   Ultra-FineWeb-L3 ở pha decay, UltraData-Math-L3 cho math.
3. Sau đó: SFT → preference/DPO → RL.

**Chọn theo ràng buộc thực tế:**
- **Compute lớn, train from scratch:** nền L1/L2 bắt buộc; L3 chỉ ở giai đoạn cuối (tỷ lệ nhỏ, tăng dần).
- **Compute nhỏ / model nhỏ / cần hiệu quả mỗi token:** nghiêng về L3 nhiều hơn — bằng chứng
  từ UltraData-Code: thay nửa token L2 bằng L3 cho **+8,42 điểm EvalPlus**. Nhưng **không bao giờ 100% L3**.
- **Chỉ fine-tune cho tác vụ cụ thể (không from scratch):** bỏ qua pre-training, đi thẳng L3 + SFT.

**Nguyên tắc an toàn:** giữ tỷ lệ dữ liệu thật ≳ dữ liệu tổng hợp; decontamination với
benchmark; giám sát vòng lặp "model tự sinh → train lại" để tránh tự đầu độc dữ liệu.

## 6. Recipe dataset cho model ~2B (kiểu MiniCPM5-2B)

Model 2B from scratch rồi post-train cần **5 nhóm dữ liệu ứng với 5 giai đoạn**:

### 6.1. Pre-training nền tảng (~85–95% tổng token)

| Miền | Dataset | Cấp |
|:---|:---|:--:|
| Web tiếng Anh | Ultra-FineWeb-L1 → Ultra-FineWeb | L1 → L2 |
| Web tiếng Trung | Ultra-FineWeb (zh), Ultra-FineWeb-L3 zh | L2/L3 |
| Đa ngữ | DCAD-2000 | L1 |
| Math | UltraData-Math-L1 (+ L2) | L1/L2 |
| Code | UltraData-Code L2 | L2 |

- Tỷ lệ trộn gợi ý (theo mix 60/30/10 của Ultra-FineWeb): web EN ~45–50%, web ZH ~20–25%,
  code ~15–20%, math ~5–10%, đa ngữ ~5–10%.
- Ngân sách tham khảo: **~2–4T token** (càng nhiều càng tốt).

### 6.2. Decay / mid-training (pha cuối, ~100–200B token)

- Trộn **L3 tổng hợp**: Ultra-FineWeb-L3, UltraData-Math-L3, code L3 (UltraData-Code).
- Tỷ lệ an toàn: L3 chiếm **~20–40%** ở giai đoạn decay, không lấn át dữ liệu thật.
- Đây là bước quyết định chất lượng reasoning (MiniCPM5-1B dùng Ultra-FineWeb-L3 tại đây).

### 6.3. SFT (post-training)

- SFT lõi đa miền: **UltraData-SFT-2605** (~15M mẫu: math, code, knowledge, IF, đa ngữ).
- SFT Agent/tool-use: **UltraData-SFT-Agent-2609** (~484K trajectory) — bắt buộc nếu cần
  năng lực agent, code-agent, search.
- Ngân sách tham khảo: ~15M mẫu × 3 epoch (~20B token).

### 6.4. Preference / DPO (tùy chọn)

- **UltraFeedback** (64K prompt → 256K response → 380K feedback) cho reward model / DPO.
- **UltraInteract_pair** (219K cặp chosen/rejected) cho DPO trên suy luận.

### 6.5. RL / RLVR (bước cuối để đạt SOTA)

- **UltraData-RL-2609** (~86K mẫu, verifiable reward: math, code, long-context, STEM) —
  dataset RL lõi của MiniCPM5-2B, dùng trong JustRL II.

### 6.6. Dữ liệu cần bổ sung ngoài danh sách UltraData

- **Long-context data** nếu muốn context 128K (như JustRL II).
- **Safety/alignment data** và dữ liệu hội thoại tổng quát (UltraData-SFT-2605 chỉ phủ một phần).
- **Decontamination** với benchmark bạn sẽ đánh giá (UltraData chỉ lo các benchmark họ biết lúc build).

**Thứ tự bắt buộc tóm tắt:** L1/L2 (web + math + code) → L3 cho decay → SFT (+ Agent) → RL.
Preference/DPO là tùy chọn nhưng rất nên có nếu cần chất lượng hội thoại tốt.
