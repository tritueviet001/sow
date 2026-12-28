# Bench kt/s — chọn tham số cho thời gian train ngắn nhất

Ngày đo: **2026-10-21**. Mục đích: trả lời “cấu hình nào train nhanh nhất” bằng **số đo thật**, không
phải bằng suy luận. Mọi điểm dưới đây chạy **đúng bước train thật** (`bench_bsz`: fwd → loss → bwd →
clip → AdamW.step), 5 bước warmup + 20 bước tính giờ, **corpus thật** `math_add8m.bin`
(145.479.034 token), ctx 512, model L12/D768/V65536 = **191.084.544 param**.

| máy | GPU | sm | bf16 tensor core | torch | nguồn |
|---|---|---|---|---|---|
| local | RTX 3060 12 GB | sm_86 | **có** (bf16 thật) | 2.7.0+cu126 | `bench_bsz` local, log scratch (gitignored) |
| Kaggle | Tesla T4 16 GB | sm_75 | **không** (bf16 mô phỏng) | 2.11.0+cu128 | <https://www.kaggle.com/code/vudieulinh001/sow-math-bench-t4>, `…-bench-t4-fp32` |

> Kaggle bỏ qua `machineShape=NvidiaL4` và vẫn cấp **T4** — hai kernel “L4” và “T4” ở trên vì vậy là
> **cùng một card**. Số liệu bf16 trên T4 là **bf16 mô phỏng** (không tensor core), không phải bf16 thật.

---

## 1. RTX 3060 12 GB (sm_86) — bf16 có tensor core thật

| dtype | `use_fused` | `grad_cp` | `micro_bsz` | token/step | **kt/s** | ms/step | peak VRAM |
|---|---|---|---|---|---|---|---|
| bf16 | **True** | False | 12 | 6.144 | 8,90 | 690,2 | 9,14 GB |
| bf16 | **True** | False | 14 | 7.168 | 9,20 | 778,8 | 10,05 GB |
| bf16 | **True** | False | **16** | 8.192 | **9,23** | 887,5 | 10,95 GB |
| bf16 | **True** | False | **18** | 9.216 | **9,30–9,34** | 987–991 | 11,85 GB |
| bf16 | True | False | 20 | 10.240 | **OOM** | — | — |
| bf16 | True | **True** | 12 | 6.144 | 7,16 | 858,0 | 4,01 GB |
| bf16 | True | **True** | 18 | 9.216 | 7,47 | 1.234,2 | 4,08 GB |
| bf16 | True | **True** | 24 | 12.288 | 7,50 | 1.638,0 | 4,41 GB |
| bf16 | True | **True** | 32 | 16.384 | 7,61 | 2.153,3 | 4,97 GB |
| fp32 | False | False | 4 | 2.048 | **4,03** | 508,2 | 8,23 GB |
| fp32 | False | False | 8 | 4.096 | **OOM** | — | — |
| fp32 | False | **True** | 12 | 6.144 | 3,61 | 1.699,7 | 5,32 GB |
| fp32 | False | **True** | 16 | 8.192 | 3,68 | 2.228,6 | 5,43 GB |

`ce_chunk` ở bsz 18, bf16 fused: **1024 → 9,13 kt/s / 11,71 GB**, **2048 → 9,30 kt/s / 11,85 GB**,
**4096 → OOM**. ⇒ mặc định **2048** là điểm tốt nhất.

**bf16 nhanh hơn fp32 +132 %** trên cùng card (9,34 so với 4,03 kt/s) — đây là toàn bộ lý do tồn tại
của nhánh này.

### 1b. Bốn knob mới (2026-10-24) đo trên RTX 3060, `nproc=1`, **V221**

Bảng §1 ở trên là **V65536** (191 M param). Mọi điểm dưới đây là **V221 (90.760.704 param)**, ctx 512,
**một GPU**, chạy **đúng bước train thật** qua harness scratch (`clear_code_cache → micro-loop
(loss/accum).backward → all_reduce_grads → clip_grad_norm_ → opt.step`), **6 bước warmup + 30 bước tính
giờ**. CV **0,0–0,4 %** trên mọi điểm tốc độ, và lặp lại đo trùng config lệch nhau **≤1,2 %** (xem bảng
bf16) — tức các chênh lệch dưới đây là **thật**, không phải nhiễu. Cơ chế từng knob ở `FP32_TRACKING.md §7`.

**(A) `accum_steps` = bậc thang VRAM↔kt/s, và nó rẻ hơn `grad_cp` ở mọi bậc** (fp32-ép):

| global tok/step | arm | ms/step | kt/s | peak VRAM | so với arm `accum=1` cùng batch |
|---|---|---|---|---|---|
| 3.072 | `bsz 6 · accum 1` | 502,0 | 6,1 | 6,46 GB | — (gốc) |
| 3.072 | `bsz 3 · accum 2` | 547,4 | 5,6 | **4,18 GB** | −8,2 % kt/s · −35 % VRAM |
| 4.096 | `bsz 8 · accum 1` | 631,3 | 6,5 | 8,22 GB | — (gốc) |
| 4.096 | `bsz 4 · accum 2` | 677,3 | 6,0 | **5,06 GB** | −6,8 % · −38 % |
| 4.096 | `bsz 2 · accum 4` | 759,9 | 5,4 | **3,31 GB** | −16,9 % · −60 % |
| 4.096 | `bsz 8 · accum 1 · grad_cp` | 881,7 | 4,6 | **2,30 GB** | −29,2 % · −72 % |
| 4.096 | `bsz 4 · accum 2 · grad_cp` | 964,8 | 4,2 | **2,01 GB** | −35,4 % · −76 % |
| 6.144 | `bsz 12 · accum 1` | 915,3 | 6,7 | 11,72 GB | — (gốc) |
| 6.144 | `bsz 6 · accum 2` | 973,7 | 6,3 | **6,81 GB** | −6,0 % · −42 % |
| 6.144 | `bsz 4 · accum 3` | 1.011,0 | 6,1 | **5,06 GB** | −9,0 % · −57 % |
| 8.192 | `bsz 16 · accum 1` | **OOM** | — | — | 3060 12 GB không vừa — **T4 16 GB cũng OOM đúng ô đó** (§2c) |
| 8.192 | `bsz 8 · accum 2 · grad_cp` | 1.780,4 | 4,6 | 2,47 GB | — |

- **Cùng global batch, accum chỉ đổi VRAM**: thuế kt/s là **−6…−9,5 %** cho một bậc accum, trong khi
  `grad_cp` lấy **−29 %** — đúng cái giá 25–33 % đã đo thật trên 2×T4 ở §2c, giờ có giải thích bằng số.
- **Tái lập giữa hai batch đo độc lập (fp32)**: `bsz 6 · accum 1` = **502,0** và **500,2** ms (**+0,4 %**),
  `bsz 4 · accum 1` = 352,3 và 354,8 ms (+0,7 %). Cùng card này, chênh lệch thật giữa các *arm* lớn hơn
  1 % thì đọc được.
- **`accum` + `grad_cp` chồng lên nhau gần như miễn phí** (+1,0 % so với `bsz 8 · grad_cp` quy về cùng
  8.192 tok): khi bước đã bị recompute chi phối, micro-step thêm không còn là bậc tự do tốn kém.
- accum **không phải xấp xỉ**: `bsz 6 · accum 2` vs `bsz 12 · accum 1` trên model thật cho loss
  **1,34525 bằng nhau từng chữ số**, `norm_rel_grad` giữa hai aggregate gradient là **3,01e-04**
  (còn `worst_rel_grad` 1,99e-03 là thước *per-tensor* — nó phóng đại vì mẫu số là `max|g|` của chính
  tensor nhỏ nhất, đừng đọc một mình nó).

**(B) Cùng câu hỏi trên nhánh bf16** (fused, tensor core thật, V221) — và cả hiệu ứng vocab compaction:

| global tok/step | arm | ms/step | kt/s | peak VRAM | repeat (2 lần đo) |
|---|---|---|---|---|---|
| 6.144 | `bsz 12 · accum 1` | 548,8 | **11,2** | 6,86 GB | 555,4 (**+1,2 %**) |
| 6.144 | `bsz 6 · accum 2` | 607,3 | 10,1 | **4,46 GB** | −9,7 % kt/s · −35 % VRAM |
| 9.216 | `bsz 18 · accum 1` | 786,2 | **11,7** | 9,63 GB | 789,6 (**+0,4 %**) |
| 9.216 | `bsz 9 · accum 2` | 813,1 | 11,3 | **5,84 GB** | −3,3 % kt/s · −39 % VRAM |

V221 so với V65536 cùng card cùng arm (§1): `bsz 12` **8,90 → 11,2 kt/s** và **9,14 → 6,86 GB**,
`bsz 18` **9,34 → 11,7 kt/s** và **11,85 → 9,63 GB** ⇒ vocab compaction cho nhánh **bf16** +26 % kt/s
và −2,3 GB, tức nó không chỉ là thứ cứu nhánh fp32 trên T4.

**(C) `tf32=True` — đòn tốc độ lớn nhất trong bốn knob, nhưng không bit-for-bit:**

| arm | fp32 thường | `tf32=True` | Δ (tính từ ms/step) | VRAM |
|---|---|---|---|---|
| `bsz 4 · accum 1` | 354,8 ms · 5,8 | 309,8 ms · 6,6 | +14,5 % | 4,71 GB (không đổi) |
| `bsz 6 · accum 1` | 500,2 ms · 6,1 | 431,0 ms · **7,1** | +16,1 % | 6,46 GB (không đổi) |
| `bsz 8 · accum 1` | 631,3 ms · 6,5 | 557,6 ms · **7,3** | +13,2 % | 8,22 GB (không đổi) |
| `bsz 12 · accum 1` | 915,3 ms · 6,7 | 795,7 ms · **7,7** | +15,0 % | 11,72 GB (không đổi) |
| `bsz 3 · accum 2` | 547,4 ms · 5,6 | 481,4 ms · 6,4 | +13,7 % | 4,18 GB (không đổi) |
| `bsz 4 · accum 2` | 677,3 ms · 6,0 | 586,5 ms · 7,0 | +15,5 % | 5,06 GB (không đổi) |
| `bsz 6 · accum 2` | 973,7 ms · 6,3 | 827,1 ms · **7,4** | +17,7 % | 6,81 GB (không đổi) |

Δ tính từ **ms/step** (kt/s đã làm tròn 1 chữ số, lấy chênh từ nó lệch tới 1,2 điểm %). **Bảy điểm, độ lợi
+13,2…+17,7 %, trung bình ~+15 %, VRAM không đổi ở mọi điểm** — và độ lợi vẫn nguyên khi `accum > 1`,
tức **hai knob cộng được chứ không đánh đổi**: thuế accum (−6…−9,5 %) nhỏ hơn độ lợi tf32 (+15 %), nên
`bsz 6 · accum 2 · tf32` đạt **7,4 kt/s ở 6,81 GB** — **nhanh hơn** `bsz 12 · accum 1` fp32 thuần
(6,7 kt/s · 11,72 GB) mà **rẻ hơn 4,9 GB**. Đó đúng là câu hỏi của T4: global 6.144 tok với VRAM của
`bsz 6` thay vì của `bsz 12`. Cực dưới của đường này cũng đáng nhớ: `bsz 4 · accum 2 · tf32` =
**7,0 kt/s ở 5,06 GB**, vẫn nhanh hơn `bsz 8 · accum 1` không cờ (6,5 kt/s · 8,22 GB) với ít hơn 3,2 GB.

Số học một bước thật (cùng trọng số, cùng batch, `bsz 12`): loss rel **7,98e-07**, `norm_rel_grad`
**8,56e-04**, mean grad cosine **0,999997**, nhưng `worst_rel_grad` **per-tensor tới 2,83e-02** (và
9,10e-02 ở `bsz 8`). ⇒ **gate bằng cổng 500 câu, không gate bằng loss** — loss lệch dưới 1e-6 sẽ *không
bao giờ* báo cho biết nếu độ lệch hướng cập nhật làm hỏng **điểm số trên tập eval**; chỉ eval bắt được.

**(D) Bỏ vòng `isfinite` trên từng tham số — 27,6 ms/bước, đo được ngay cả với `nproc=1`** vì guard
không phụ thuộc `world`:

| arm | cũ: 399 × `isfinite(p.grad).all()` rồi clip | mới: clip + 1 scalar | saved | 3 blocks (old / new) |
|---|---|---|---|---|
| fp32 `bsz 8` | **32,13** ms | **4,52** ms | **27,6 ms = 4,4 % bước** | 33,6/32,1/32,1 · 4,5/4,5/4,4 |
| bf16 `bsz 12` fused | **32,99** ms | **4,70** ms | **28,3 ms = 4,1 % bước** | 33,1/33,0/32,3 · 4,7/5,2/4,4 |

clip tự nó ~4,5 ms; **27,6 ms còn lại là stall đồng bộ GPU→CPU** của ~400 lần `.item()` nằm trong launch
stream. Số **399 lần sync là thuộc tính kiến trúc** (đếm tensor có grad, không đổi theo card) nên hướng
kết luận áp dụng cho T4, nhưng **độ dài mỗi stall thì phải đo trên T4** — ở đó bước 812–899 ms
(§2c, `bsz 6`) nên nếu stall tương đương thì đây là ~3 % bước.

**(E) Bucket hoá all-reduce — đo được *phía giá*, chưa đo được *phía lời*:**

| `grad_bucket_mb` | số collective (= số bucket) | scratch | gather+scatter/bước |
|---|---|---|---|
| 8 | 49 | 9,0 MB | 4,71 ms |
| **32** (mặc định) | **12** | 31,0 MB | **4,47 ms** |
| 128 | 3 | 126,2 MB | 4,45 ms |

Tổng grad thật **90.710.784 fp32 trên 399 tensor** ⇒ một vòng per-parameter là **399 collective**, bucket
32 MB còn **12**. Chi phí copy **phẳng theo `bucket_mb`** (4,45–4,71 ms), nên 32 MB là đúng chỗ gập:
128 MB chỉ giảm 12→3 collective mà tốn gấp ~4× RAM, 8 MB trả gấp ~4× số collective để tiết kiệm 22 MB
không đáng. Điểm **`bsz 16 · fp32 · accum 1` OOM** trên 3060 12 GB trùng với điểm OOM cùng config trên
T4 16 GB (§2c) ⇒ trần VRAM của hai card cho shape này coi như nhau, và đó là lý do `accum` đáng đo trên
T4 hơn là `bsz` lớn hơn.

**Trục bench mới cho đúng câu hỏi còn thiếu: `bench_grad_bucket_mb="0,32"`.** `0` = một collective
**PER PARAMETER** (đúng vòng lặp trước khi bucket hoá, qua `_flat_buckets(ps, 0)` ⇒ mỗi tham số một bucket),
`32` = mặc định. Hai arm chạy trong **cùng một session**, summary in `bucket=32MB vs one collective per
param … +x % kt/s (từ ms), −y ms/step`. Lý do trục này tồn tại chứ không so old/new bằng hai session:
**kt/s T4 không tái lập giữa session (9,6–17,3 %, §2c)** — dải nhiễu đó lớn hơn chính hiệu ứng cần đo.
Mặc định `""` = không quét, dùng `grad_bucket_mb` của run (bench cũ giữ nguyên từng chữ số). Ở `nproc=1`
trục tự gập về một điểm và **in ra lý do** (`all_reduce_grads` về sớm, không có collective nào để gộp),
nên không bao giờ có một bảng in hai arm **giống hệt nhau** rồi so giữa chúng. Layout bucket được quyết
định **một lần** là có chủ ý (quyết định lại giữa chừng = hai rank lệch nhau một collective = treo máy),
nên giữa hai arm phải gọi `reset_grad_buckets()` — thiếu nó thì arm thứ hai âm thầm chạy lại layout của
arm đầu và phép so sánh **không đo cái gì cả**. `test §12` ghim đúng hai nửa đó: đổi cap mà không reset
⇒ không đổi gì, reset ⇒ đúng số collective và grad vẫn bit-exact.

**(F) `preload` corpus (cap 2 GiB): không mua gì trên local, và đó là kết quả đúng như cơ chế.** Corpus
291 MB **đã nằm sẵn trong page cache** (machine 15 GB RAM, 5 GB khả dụng), nên `np.fromfile` chỉ
chuyển tiền trả từ `get_batch` sang `setup`. Bốn run xen kẽ on/off tại `bsz 8 · fp32`: **631,7/636,9** ms
(on) vs **634,8/639,6** ms (off) ⇒ **+0,45 % kt/s, trong nhiễu**. Trên bf16 `bsz 12`: 545,5 vs 548,0 ms
(**+0,5 %**). Giá thật của nó là **+291 MB RAM thường trực**, còn *lời* chỉ xuất hiện với **page cache
lạnh** — mà ngay trên T4 cũng không lạnh: epoch thật (`RUNS.md §20.1`) in `preloaded into RAM in 0.1s,
291 MB` và `kt_s` median **6,66** nằm **trong** dải bench §2c, vì chính `hf_fetch` đã đọc file một lần
trước khi sampler chạy. Đường chưa đo: corpus gắn dạng Kaggle dataset trên storage network-backed.

**Bốn thứ phép đo này KHÔNG trả lời được** (cần 2×T4; `bench_accum` + `bench_bsz` +
`bench_grad_bucket_mb` in sẵn dòng so sánh trong **một** session): (1) lời của bucket hoá — `world=1` thì
`all_reduce_grads` về sớm, không có collective nào để gộp, nay đã có arm `0` vs `32` để đo nó trên T4 mà
không phải so hai session; (2) kt/s tuyệt đối của accum/tf32 trên T4 (ở đây là 3060); (3) tf32 có qua cổng
500 câu không; (4) preload với page cache lạnh.


## 2. Kaggle Tesla T4 16 GB (sm_75) — bf16 **mô phỏng**, không tensor core

> ⚠️ Các dòng **bf16** dưới đây đo được khi `dtype=auto` còn tồn tại (nó chọn bf16 trên T4). Từ
> **2026-10-21** `auto` đã bị bỏ và mode `bf16` chỉ nhận trên card có tensor core bf16 **thật**, nên
> **trên T4 `dtype` chỉ còn ra fp32** — bảng vẫn giữ nguyên vì nó là *số đo*, và vì nó cho biết chính
> xác cái giá của quyết định đó: 2,65 → 1,67 kt/s.

| dtype | `use_fused` | `head_bf16` | `grad_cp` | `micro_bsz` | **kt/s** | ms/step | peak VRAM |
|---|---|---|---|---|---|---|---|
| bf16 *(auto cũ)* | **True** | True | False | 12 | 2,54 | 2.414,8 | 9,14 GB |
| bf16 *(auto cũ)* | **True** | True | False | 16 | 2,61 | 3.139,0 | 10,95 GB |
| bf16 *(auto cũ)* | **True** | True | False | 20 | 2,63 | 3.888,5 | 12,75 GB |
| bf16 *(auto cũ)* | **True** | True | False | **24** | **2,65** | 4.644,6 | 14,55 GB |
| bf16 *(auto cũ)* | True | True | False | 32 | **OOM** | — | — |
| bf16 *(auto cũ)* | False | True | False | 12 | 2,16 | 2.839,1 | 11,16 GB |
| bf16 *(auto cũ)* | False | True | False | 16 | 2,18 | 3.752,6 | 13,23 GB |
| bf16 *(auto cũ)* | False | **False** | False | 8 | 1,54 | 2.663,9 | 9,09 GB |
| bf16 *(auto cũ)* | False | **False** | False | 12 | 2,01 | 3.063,1 | 11,16 GB |
| bf16 *(auto cũ)* | False | **False** | False | 16 | 2,06 | 3.976,9 | 13,23 GB |
| **fp32** (= mode duy nhất trên T4 nay) | False | False | False | 8 | **1,67** | 2.459,3 | 11,87 GB |
| **fp32** | False | False | False | 12 | **OOM** | — | — |

Hiệu ứng riêng từng tham số (cùng dtype, cùng bsz):

| đổi | tác động |
|---|---|
| `use_fused` False → True | **+17,6 %** (bsz 12) · **+19,5 %** (bsz 16) kt/s, **−2,0…−2,3 GB** VRAM |
| `head_bf16` False → True | **+7,5 %** (2,16 vs 2,01 ở bsz 12) |
| `grad_cp` True → False | **+19…+23 %** (so `epoch1` 1,61 với 2,01 cùng cấu hình) |

## 2b. 2 GPU thật (`nproc=2`, data parallel) — **đo từ run 1 epoch, không phải bench 20 bước**

Một session Kaggle T4 là **2 GPU** (đo ở `RUNS.md §14.6`) và tính quota theo wall-clock, nên GPU thứ hai
miễn phí về quota. Run `thongminhyeunu/sow-math-fp32-2gpu` chạy **trọn 1 epoch** với cấu hình dưới đây;
số là trung bình trên **17.759 bước** (`runs/kaggle-fp32-2gpu-train-log.csv`), kt/s phẳng **4,32–4,39**
suốt run nên không phải may mắn của 20 bước đầu.

| cấu hình | token/step (toàn cục) | **kt/s** | VRAM mỗi GPU | 1 epoch |
|---|---|---|---|---|
| fp32 · `nproc=2` · per-GPU `bsz 8` · `grad_cp=False` | 8.192 | **4,34** | 11,87 GB | **9,32 h** |
| (cùng máy, 1 GPU, per-GPU `bsz 8`) | 4.096 | 1,67 | 11,87 GB | 24,2 h |

⇒ 2 GPU cho **2,6×** throughput của 1 GPU (không chỉ 2×: batch toàn cục 8.192 dùng GPU hiệu quả hơn), và
1 epoch **gọn trong một phiên** (9,32 h < 11,5 h budget) thay vì 2 phiên như dự tính ở `RUNS.md §16.2`
(3,17–3,25 kt/s). Đây cũng là cấu hình đã đạt **118/500 = 23,60 %** với **118/118 = 100 %** in-range —
trùng khớp tham chiếu dense fp32 (`RUNS.md §17.4`).

### 2c. V221 — lưới `grad_cp × bsz × zero_opt` trên 2×T4, **4 run** (2026-10-24, account 2)

Cả 4 kernel cùng `nproc=2 · dtype=fp32 · use_fused=0 · head_bf16=0 · bench_steps=20`, corpus qua
`hf_token` nên **V221 tới runner** (`[vocab] map compact: 65536 -> 221`, `90.760.704` param, sha1
`3d817e1edcb3`); `param_checksum` hai rank khớp ở cả 4 run:

| run | kernel | `bench_bsz` |
|---|---|---|
| 1 | `sow-math-v221-bench-2gpu` | 10,12,14,16 |
| 2 | `sow-math-v221-small-bsz-2gpu` | 6,8,10,12 |
| 3 | `sow-math-v221-large-bsz-2gpu` | 14,16,20,24,32 |
| 4 | `sow-math-v221-bsz4-2gpu` | 4,6,8 |
| 5 | `sow-math-v221-bsz1-2gpu` | 1,2,3 |

**Bảng chính `grad_cp=0 · zero_opt=0`** — mỗi ô là `kt/s · ms/step`; số trong ngoặc là tản kt/s giữa
các run đo trùng config:

| `bsz` (per GPU) | token/step | run 1 | run 2 | run 3 | run 4 | run 5 | peak VRAM/GPU |
|---|---|---|---|---|---|---|---|
| 1 | 1.024 | — | — | — | — | **4,26** · 240 | 2,44 GB |
| 2 | 2.048 | — | — | — | — | **5,89** · 348 | 3,30 GB |
| 3 | 3.072 | — | — | — | — | **6,75** · 455 | 4,17 GB |
| 4 | 4.096 | — | — | — | **6,44** · 636 | — | 5,04 GB |
| 6 | 6.144 | — | **7,57** · 812 | — | 6,84 · 899 | — | 6,78 GB |
| 8 | 8.192 | — | **7,57** · 1.082 | — | 6,66 · 1.229 | — | 8,53 GB |
| 10 | 10.240 | **8,15** · 1.256 | 7,11 · 1.440 | — | — | — | 10,27 GB |
| 12 | 12.288 | **7,84** · 1.567 | 7,07 · 1.737 | — | — | — | 12,02 GB |
| 14 | 14.336 | 7,19 · 1.994 | — | **8,43** · 1.700 | — | — | 13,76 GB |
| 16 | — | **OOM** | — | **OOM** | — | — | — |

**Peak VRAM là một đường thẳng đo được:** `peak(bsz) ≈ 1,57 + 0,87·bsz` GB — khớp cả **14/14** điểm từ
`bsz 1` tới `bsz 14` với sai số ≤ 0,02 GB (1,57+0,87=2,44 → đo 2,44; 1,57+12,18=13,75 → đo 13,76). Đây là
con số **tái lập tuyệt đối** giữa các session và là căn cứ duy nhất dùng được để chọn `bsz`.

**Hai kết luận có độ tin cậy hoàn toàn khác nhau:**

- **VRAM tái lập tuyệt đối (sai số ~0).** Cùng `bsz` cho **đúng cùng** peak ở **mọi** session đo trùng:
  6,78 (run 2 & 4) · 8,53 (2 & 4) · 10,27 (1 & 2) · 12,02 (1 & 2) · 13,76 (1 & 3); `bsz 16` **OOM** ở cả
  run 1 lẫn run 3.
- **kt/s KHÔNG tái lập giữa session (lệch 9,6 – 17,3 %).** Cùng config: `bsz 10` 8,15 vs 7,11 (−12,8 %);
  `bsz 12` 7,84 vs 7,07 (−9,8 %); `bsz 14` 7,19 vs 8,43 (+17,3 %). Nhiễu này **lớn hơn** chênh lệch giữa
  các `bsz` (4–8 %) ⇒ **không thể chốt `bsz` nào nhanh hơn từ bảng này**; chỉ so được **trong cùng một
  run**. So trong cùng run: run 2 `6 ≈ 8 (7,57) > 10 (7,11) > 12 (7,07)`; run 4 `6 (6,84) > 8 (6,66) >
  4 (6,44)`; run 1 `10 (8,15) > 12 (7,84) > 14 (7,19)`.

**Bốn ô còn lại** (kt/s của một run đo được ô đó; `zo=0` / `zo=1` đổi VRAM đúng −0,36 GB ở mọi `bsz`):

| `bsz` | gc0·zo1 | gc1·zo0 | gc1·zo1 | VRAM (zo0 / zo1) |
|---|---|---|---|---|
| 1 | 3,78 | 3,42 | 2,97 | 1,90 / 1,36 GB |
| 2 | 5,40 | 4,54 | 4,19 | 1,90 / 1,36 GB |
| 3 | 6,29 | 5,01 | 4,68 | 1,90 / 1,45 GB |
| 4 | 5,83 | 4,69 | 4,55 | 1,91 / 1,54 GB |
| 6 | 6,49 | 4,80 | 4,78 | 2,10 / 1,74 GB |
| 8 | 6,55 | 5,05 | 4,92 | 2,30 / 1,94 GB |
| 10 | 7,05 | 5,42 | 5,32 | 2,50 / 2,14 GB |
| 12 | 7,00 | 5,28 | 5,27 | 2,70 / 2,34 GB |
| 14 | 7,79 | 5,71 | 5,61 | 2,90 / 2,54 GB |

Ở `grad_cp=1` và `bsz ≤ 3` VRAM **phẳng 1,90 GB** (zo1: 1,36) — activation đã nhỏ hơn cả phần static + misc,
nên cộng thêm `bsz` không tốn gì; đây là sàn của cấu hình.

**`zero_opt` (a):** −0,36 GB ở **mọi** ô (đúng `4·P/2 = 0,363 GB`) và **không mở thêm `bsz` nào** (16 vẫn
OOM) ⇒ **ở V221 giữ `zero_opt=False`**. Giá kt/s trong bảng này có ô ~1 %, có ô ~13 % (bsz 4) và thậm chí
*âm* (bsz 8, run 4: 6,66 → 6,85) — đều nằm trong nhiễu session, đừng đọc quá kỹ.

**`grad_cp` (c):** bật chỉ để `bsz 16` chạy được (5,71 kt/s · 3,10 GB, run 3), và **tăng tới `bsz 32` cũng
không lấy lại kt/s** — trong run 3 (cùng session, nên so được): `14→5,71 · 16→5,71 · 20→5,89 · 24→5,81 ·
32→5,92`, VRAM 2,90 → 4,88 GB. Tức `grad_cp=True` chậm hơn `grad_cp=False` ~25–33 % ở cùng session và
`bsz` lớn hơn **không** bù được.

**Epoch (phép chia, KHÔNG phải đo):** `144.953.856 token ÷ kt/s` với `grad_cp=0` ⇒ bsz **1 ≈ 9,4 h** ·
2 ≈ 6,8 · 3 ≈ 6,0; 4 ≈ 6,3; 6 ≈ 5,3–5,9; 8 ≈ 5,3–6,0; 10 ≈ 4,9–5,7; 12 ≈ 5,1–5,7; 14 ≈ 4,8–5,6. Từ `bsz 3`
trở lên epoch **~5–6 h ở mọi `bsz`** — chỉ `bsz 1–2` chậm thấy rõ, vì kt/s chưa tới vùng bão hoà.

**Sức chứa model (nhân từ hằng số đã đo, KHÔNG phải đo trực tiếp):** trainer giữ **16 B/param** — `master
fp32 4 + AdamW fp32 8 + grad fp32 4`, đúng bằng log (`master fp32 0,36 GB + AdamW fp32 0,73 GB` ở 90,76 M
param ⇒ 4 và 8 B/param); `zero_opt` shard 8 B đó nên còn **12 B/param mỗi rank**. Với T4 ~14 GB dùng được,
trần *chỉ tính state* là `14 GB ÷ 12 B ≈ 1,2 B param` (activation ăn thêm) — tức cùng lắm cỡ **~1 B param**
trên 2×T4, còn **13 B thì cần ~11× chỗ đó**.

### 2d. V65536 — cùng lưới, corpus qua dataset (`/kaggle/input`, **không** có `vocab_map.npz`)

Cùng kernel, cùng 2×T4, nhưng `--dataset vudieulinh001/sow-math-add8m-data` và **không** `hf_token` ⇒
runner in `[vocab] no map -> the full 65536-id vocab is used`, `191.084.544` param. `bench_steps=20`:

| `grad_cp` | `zero_opt` | `micro_bsz` | **kt/s** | ms/step | peak VRAM/GPU |
|---|---|---|---|---|---|
| False | 0 | 8 | ~~2,58~~ ⚠ | ~~3.179~~ | 11,62 GB |
| False | 0 | 10 | 3,93 | 2.606 | 13,34 GB |
| False | 0 | 12 | **OOM** | — | — |
| False | 1 | 8 | 4,26 | 1.924 | 10,86 GB |
| False | 1 | 10 | **4,49** | 2.281 | 12,57 GB |
| False | 1 | 12 | 3,92 | 3.136 | **14,29 GB** |
| False | 1 | 13 | **OOM** | — | — |
| True | 0 | 8…14 | 3,54 · 3,78 · 3,78 · 3,47 · 3,61 | 2.312–3.973 | 4,96–5,12 GB |
| True | 1 | 8…14 | 3,49 · 3,72 · 3,74 · 3,78 · 3,80 | 2.349–3.772 | 4,19–4,35 GB |

⚠ **Điểm `grad_cp=0 · zero_opt=0 · bsz 8` là outlier, không dùng.** Nó chậm hơn cả `bsz 10` (3.178 ms so
với 2.606 ms — batch nhỏ hơn mà chậm hơn), và **lệch hẳn với số đo cùng cấu hình của chính repo**:
`RUNS.md §17.4` chạy đúng `nproc=2 · fp32 · per-GPU bsz 8 · V65536` và đo **4,34 kt/s**, trùng với nhánh
`zero_opt=1` ở đây (4,26). ⇒ kt/s thật của ô đó ~4,3, và con số "+65 % kt/s" mà phần summary in ra bị
chi phối bởi outlier này — **shard không làm bước nhanh hơn**.

**Đọc kết quả:**
- **Toàn cảnh kt/s:** V65536 ở 3,5–4,5 kt/s so với V221 ở 7–8 kt/s ⇒ vocab compaction gần **gấp đôi**
  throughput, đúng là lý do tồn tại của §5.
- **`zero_opt`:** **−0,76 GB ở mọi điểm** (`4·P/2 = 0,763 GB`, khớp). Khi `grad_cp=True` (bước không bị
  activation chi phối) giá chỉ **~1,5 % kt/s** ⇒ shard gần như miễn phí. Khi `grad_cp=False` (sát trần VRAM)
  kt/s nhiễu và có vẻ *nhanh hơn* — nhưng outlier ở trên là cảnh báo rõ: vùng này **không đo tin được**,
  nên **không** kết luận shard làm nhanh.
- **Điểm quyết định:** `zero_opt` đưa `bsz 12` từ **OOM → 14,29 GB** (planner dự 14,28 — khớp trong 0,01);
  `bsz 13` vẫn OOM. Nhưng `bsz 12` **chậm hơn** `bsz 8–10` ⇒ `zero_opt` ở V65536 là để *mở batch lớn hơn*
  (lý do động học/global batch), **không** phải để nhanh hơn hay nhét vừa một config vốn vẫn vừa ở bsz 8–10.

---

## 3. Run thật đang có — `sow-math-fp32-epoch1` (T4)

| | |
|---|---|
| Log | <https://www.kaggle.com/code/tritueviet/sow-math-fp32-epoch1> |
| `resolve_dtype` **thực tế** | `resolved bf16 (bf16_supported=True, sm_75)` ⇒ **bf16**, `fused=False` |
| Cấu hình | `use_fused=False · head_bf16=False · grad_cp=True · micro_bsz=12 · ctx 512` (7.680 tok/step khi grad_cp) |
| Đo thật | 10.638 bước · **65.359.872 token** (= 44,9 % một epoch) · 690,1 min · **avg 1,61 kt/s** · VRAM 5,2 GB |
| Loss | 11,2411 → **0,903** (EMA) — khoẻ, đúng đà |
| `[ternary:final]` | −1=33,20 % 0=33,64 % +1=33,16 % (master sạch, không hỏng) |
| File ra | `sow-math-bf16-final.pth` (KHÔNG phải `sow-math-fp32-final.pth` — tên file đã tố cáo dtype) |
| **Chấm test** (`--bitnet`) | **103/500 = 20,60 %** · in-range ±999: **103/118 = 87,29 %** · ngoài ±999: 0/382 = 0 % |
| Chấm test (`--fp32-eval`) | 0/500 — bỏ ternary thì master thô không phải model (QAT: model *là* bản ternary hoá) |

**⇒ bf16 chạy được.** Ở **44,9 % một epoch** đã đạt **87,29 % in-range** (tham chiếu dense `2.0/sow-math`
sau **1 epoch đầy đủ**: 118/500 = 23,60 % với **118/118 = 100 %** in-range), loss 0,903 so với 0,885 của
tham chiếu `sow-ternary` — tức đang **đúng đà**. Cùng checkpoint này ở nhánh fp16 trước đây là **0/500
sau cả 3 epoch**. Log: [`runs/kaggle-bf16-ep1-eval-bitnet.txt`](runs/kaggle-bf16-ep1-eval-bitnet.txt).

**Nhưng đây là cấu hình chậm nhất trong mọi tổ hợp bf16**: preset ghim `use_fused=False` +
`head_bf16=False` + `grad_cp=True`. Cùng bsz 12, chỉ cần `use_fused=True` là 2,54 kt/s (**+58 %**).

## 4. Bốn điều số liệu nói (và một điều tài liệu nói sai)

1. **`auto` đã bị bỏ, và trên T4 mode `bf16` bị ÉP về fp32.** `is_bf16_supported()` từ torch ~2.9 tính
   cả bf16 mô phỏng nên trả `True` trên `sm_75` — đúng vì thế run T4 gắn nhãn "fp32" lại train bằng bf16
   suốt 10.638 bước (§3). Trainer nay hỏi `bf16_native()` (compute capability ≥ 8) chứ không hỏi torch:
   **T4 ⇒ fp32**, `use_fused`/`head_bf16` tự tắt. Chỉ còn 2 mode, `bf16` và `fp32`.
2. **Cái giá của quyết định đó, đo được:** bf16 mô phỏng trên T4 cho **2,54–2,65 kt/s**, fp32 cho
   **1,67** ⇒ lấy đúng nghĩa "bf16 = tensor core thật" thì trả **+59 %** thời gian. Số của cả hai đường
   đều nằm ở đây để đọc lại khi cần.
3. **`grad_cp` là chi phí thuần khi VRAM cho phép**: −19…−23 % kt/s. Bật chỉ khi cần nhét batch lớn hơn.
4. **kt/s bão hoà**: 3060 ở bsz 16–18, T4 ở bsz ~24 (bf16) / 8 (fp32). Vượt điểm gãy thì trả GB để đổi
   lấy < 2 %. `ce_chunk=2048` giữ nguyên (1024 chậm hơn, 4096 OOM ở bsz 18).

## 5. Tham số khuyến nghị

| card / corpus | `nproc` | `dtype` | `use_fused` | `grad_cp` | `zero_opt` | `micro_bsz` (per GPU) | kt/s | VRAM/GPU | 1 epoch (145,0 M token) |
|---|---|---|---|---|---|---|---|---|---|
| **T4 ×2 · V221** — khuyến nghị (§2c) | **2** | **`fp32`** (bị ép) | — (tự tắt) | **False** | **False** | **6** | 6,84–7,57 | **6,78 GB** | ~5,3–5,9 h |
| T4 ×2 · V221 — batch lớn, dư ~3,6 GB | 2 | `fp32` | — | False | False | 12 | 7,07–7,84 | 12,02 GB | ~5,1–5,7 h |
| T4 ×2 · V221 — lớn nhất còn vừa | 2 | `fp32` | — | False | False | 14 | 7,19–8,43 | 13,76 GB | ~4,8–5,6 h |
| T4 ×2 · V65536 (§2d) | 2 | `fp32` | — | False | False | 8–10 | 4,26–4,49 | 10,9–12,6 GB | ~9,0–9,5 h |
| T4 ×2 · V65536, `bsz 12` | 2 | `fp32` | — | False | **1** (bắt buộc) | 12 | 3,92 | 14,29 GB | — |
| T4 16 GB, 1 GPU | 1 | `fp32` | — | False | False | 8 | 1,67 | 11,87 GB | 24,2 h (3 phiên) |
| RTX 3060 12 GB | 1 | `bf16` (sm_86) | True | False | False | **18** (chắc ăn: 16) | 9,34 | 11,85 GB | **4,3 h** |
| T4 nếu cho phép bf16 mô phỏng | 2 | `bf16` | True | False | False | 24 | (ước 5,3) | 14,55 GB | (ước 7,6 h) |

Trên T4, **dùng cả 2 GPU là mặc định đúng**: quota tính theo wall-clock nên GPU thứ hai miễn phí. Sau vocab
compaction (**V221**), fp32 **không còn OOM ở bsz 12**: `bsz 4…14` đều vừa (5,04 → 13,76 GB), chỉ `bsz 16`
mới OOM. **Chọn `bsz` theo VRAM và theo ý nghĩa batch, KHÔNG theo kt/s**: ở §2c chênh kt/s giữa các `bsz`
trong dải 4–14 (4–8 %) nhỏ hơn nhiễu giữa session (9,6–17,3 %), và thời gian epoch ~5–6 h ở mọi `bsz`.
`grad_cp` **không đáng**: trong cùng session nó chậm hơn 25–33 % và tăng tới `bsz 32` cũng không lấy lại được
kt/s. `zero_opt` giữ **False** ở V221 (−0,36 GB, không mở thêm `bsz`, giá kt/s nằm trong nhiễu); chỉ bật khi
*cần* `bsz 12` trên đường **V65536** (nơi nó là ranh giới OOM↔vừa).

**Cấu hình khuyến nghị cho T4 ×2, V221** — `micro_bsz=6` ⇒ batch toàn cục **6.144 tok/step**, đúng batch
tham chiếu của cả ba nhánh, và `warmup_tokens 1.640.448 ÷ 6.144 = **đúng 267 bước**` như lịch gốc. VRAM
6,78 GB (dư hơn nửa card):

```bash
cd 2.1/sow-math
python3 scripts/push_kernel.py --account <acc> --slug sow-math-v221-epoch1 \
    --machine-shape NvidiaTeslaT4 \
    smoke=False nproc=2 micro_bsz=6 grad_cp=False zero_opt=False \
    dtype=fp32 use_fused=False head_bf16=False \
    lr_init=6e-4 lr_final=6e-5 warmup_tokens=1640448 \
    exit_tokens=144949248 time_budget_min=690 ckpt_every_min=20 resume=none \
    [hf_token=$HF_TOKEN]        # bắt buộc nếu corpus đi qua HF (map đi kèm .bin ⇒ V221)
python3 scripts/kg.py --account <acc> watch <owner>/sow-math-v221-epoch1
```

> Đổi `micro_bsz=12` nếu muốn global batch gấp đôi (12.288, VRAM 12,02 GB) — nhưng §2c cho thấy kt/s
> **không phân biệt được** giữa các `bsz` ≥ 4, nên đây là lựa chọn về kích thước batch, không phải tốc độ.

> **`warmup_tokens=1640448`** pin warmup theo **token**, nên nó đúng với **mọi** `micro_bsz`/`nproc` —
> `warmup_steps` là số bước nên chỉ đúng ở một batch shape (bsz 6 · nproc 2 ⇒ 267 bước; bsz 12 ⇒ 134).
> **`hf_token`
> là thứ quyết định V221 hay V65536:** có token (hoặc dataset có kèm `vocab_map.npz`) ⇒ map tới runner ⇒
> V221; chỉ `--dataset` mà không có map ⇒ lặng lẽ về **V65536** và mọi con số ở trên đổi (xem §2d).

> **Ứng viên cho phiên T4 kế tiếp (chưa chốt, vì chưa đo trên sm_75):** `micro_bsz=6 · accum_steps=2 ·
> tf32=True` cho global **12.288 tok/step** ở VRAM của `bsz 6` (~6,8 GB thay vì 12,02 GB). Trên 3060 cùng
> shape, tổ hợp này **nhanh hơn** `bsz 12 · accum 1` fp32 thuần (+10 % kt/s) mà **rẻ hơn 4,9 GB** (§1b C).
> Điều kiện để nó thành khuyến nghị: (1) độ lợi tf32 đo lại trên T4, (2) **qua cổng 500 câu** — tf32 không
> bit-for-bit với nhánh fp32 tham chiếu, (3) `accum_steps` được lưu vào checkpoint để resume không âm thầm
> đổi batch shape (`_GUARD_WARN` sẽ in cảnh báo nếu khác).

> **Lời của bucket hoá đo được trong cùng một session, không cần so hai commit:** thêm
> `bench_grad_bucket_mb=0,32` khi chạy bench trên `nproc=2` — summary in `bucket=32MB vs one collective per
> param … +x % kt/s (từ ms)` cho từng điểm, với `0` = đúng vòng lặp per-parameter cũ (399 collective). Trên
> `nproc=1` trục tự gập về một điểm và in ra lý do, nên local không thể vô tình tạo một phép so sánh rỗng.

## 6. Chưa kiểm

- **`fused` vs `eager` trên sm_75 chưa có test đối chiếu.** `test_sow_math_fp32.py` §7 (cùng trọng số,
  cùng batch, loss lệch 2,2e-4, grad lệch ≤ 3,6 %) chạy trên **sm_86**. Trên T4 8 kernel bf16 **biên dịch
  và chạy được** (đã đo ở bảng 2, không NaN), nhưng chưa so tensor với eager trên chính card đó.
- **Planner vẫn là ước lượng thành phần**: dự 9,18 GB vs đo **9,14 GB** ở bsz 12 (−0,04 GB) — khớp ở điểm
  này, chưa fit từ toàn bộ đường cong.
- **Chưa có điểm đo bf16 *thật* (tensor core)**: T4 sm_75 không có, và `NvidiaL4` là **competition/admin
  only** trên Kaggle (P100 đã nghỉ 2026-09-15) ⇒ bf16 tensor core thật chỉ đo được trên 3060 local.
- **2 GPU đã quét đủ lưới** — không còn là suy luận. `BENCH.md §2c / §2d` đo thật `bsz × grad_cp ×
  zero_opt` trên 2×T4, cả đường **V221** lẫn **V65536** (`bench_grad_cp=0,1 bench_zero_opt=0,1`). Kết quả
  chốt ở §5: V221 dùng `bsz 12 · grad_cp=False · zero_opt=False` (12,02 GB · 7,84 kt/s); V65536 dùng
  `bsz 8–10` (grad_cp cũng không đáng), `bsz 12` chỉ vừa khi bật `zero_opt`.
- **Chưa đối chiếu số học 2 GPU vs 1 GPU** trên cùng batch: `param_checksum` chứng minh hai rank là **một
  model** với nhau (khớp 6 chữ số), nhưng không chứng minh 2 GPU cho **cùng kết quả** với 1 GPU trên cùng
  dữ liệu — muốn thế phải chạy cùng batch đã chia đôi, hiện chưa có.
- **Ba knob mới (2026-10-24) đã có điểm đo — nhưng đo trên 3060 `nproc=1`, không phải T4.** Số đầy đủ ở
  **§1b**; tóm tắt: `accum_steps` −6…−9,5 % kt/s cho −42…−57 % VRAM cùng global batch (rẻ hơn `grad_cp`
  vốn lấy −29 %, và accum ≡ batch lớn về số học với `norm_rel_grad` 3,01e-04), `tf32=True` **+13,2…+17,7 %
  kt/s với VRAM không đổi**, bỏ vòng `isfinite` **−27,6 ms/bước**. Ba thứ vẫn còn mở, và cả ba đều cần
  chính máy đó:
  - **Lời của bucket hoá (`grad_bucket_mb=32`)** — `world=1` thì `all_reduce_grads` về sớm nên local
    không có collective nào để gộp. Local đã đo **phía giá**: 399 collective → **12**, gather+scatter
    **4,47 ms/bước** và **phẳng theo `bucket_mb`** (8 MB→49 bucket/4,71 ms, 128 MB→3/4,45). Phép đo đúng
    trên T4 nay là **một lệnh bench**: `bench_grad_bucket_mb=0,32` (`0` = một collective per parameter =
    hành vi commit cũ, `32` = mặc định), hai arm cùng session nên dải nhiễu giữa session 9,6–17,3 % không
    nuốt mất hiệu ứng; ước lợi 2,6–5,2 % thời gian bước (`RUNS.md §16`).
    **Phía an toàn thì đã có bằng chứng thật**: epoch `RUNS.md §20` chạy **23.592 bước** trên 2×T4 với
    `grad_bucket_mb=32` — `skipped=0`, hai rank in `param checksum` **giống nhau từng chữ số**
    (`24460.174912`), cổng 500 câu **119/500** (in-range 118/118) ⇒ 12 collective/bước không làm đổi số
    học, cái còn thiếu chỉ là **con số tốc độ**.
  - **`accum_steps` trên T4** — câu hỏi cụ thể: `bsz 6 × accum 2` (global 12.288, VRAM theo `bsz 6`
    ≈ 6,78 GB) so với `bsz 12 × accum 1` (global y hệt, 12,02 GB). Local trả lời **−6,0 % kt/s** cho bậc
    accum đầu tiên, và **tf32 trả thừa cái giá đó** ⇒ ứng viên cấu hình nhanh nhất của nhánh fp32.
    Bảng summary in sẵn dòng `accum=2 x bsz=6 vs plain bsz=12 (same global batch 12,288 tok)`.
  - **`tf32=True` trên T4** — độ lợi chưa đo trên sm_75 (TF32 tensor core 32,5 vs 8,1 TFLOPS, nên hướng
    là cùng chiều), và **phải gate bằng cổng 500 câu chứ không phải bằng loss**: một bước thật có loss lệch
    7,98e-07 / mean grad cosine 0,999997 nhưng `worst_rel_grad` per-tensor tới 2,83e-02 — loss sẽ không bao
    giờ tự báo. Đo `bench` trước, rồi `exit_tokens` nhỏ + `sow_math_eval.py`.
- **`preload` corpus: local không mua gì (+0,45 %, trong nhiễu)** vì file 291 MB đã nằm trong page cache.
  **Đã đo trên T4** (`RUNS.md §20.1`, epoch thật 2026-10-25): `preloaded into RAM in 0.1s, 291 MB`, và
  `kt_s` median **6,66** (min 6,22 · max 7,15) nằm **trong** dải bench §2c 6,84–7,57 ⇒ không có dấu vết
  page-fault nào phải trả. Cơ chế: chính `hf_fetch` đọc file một lần trước ⇒ **page cache đã nóng sẵn**
  trên đường `hf_token`, nên *lời* của preload ở đường đó gần 0; giá vẫn là **291 MB RAM** thường trực.
  **Chưa đo**: corpus gắn dạng Kaggle dataset trên storage network-backed (đường `--dataset`).
