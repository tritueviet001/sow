# Tracking — sow-math (2.1): ternary b1.58 trên đường compute bf16 / fp32

Cập nhật: 2026-10-23. Mục đích: ghi lại **cơ chế, số đo thật, bug đã bắt, hạn chế, việc tiếp theo** của
bản trainer [`sow_math_train_fp32.py`](sow_math_train_fp32.py) — ternary BitNet b1.58 chạy trên đường
compute **bf16** (card Ampere trở lên) hoặc **fp32**. Máy đo local: **RTX 3060 12 GB (sm_86)**, torch
2.7.0+cu126, nvcc 12.4.

> **Từ 2026-10-23 model chạy `V221`, không phải `V65536`** (vocab compaction, §5). Mọi số đo ở §2 là
> *trước* thay đổi đó và được giữ nguyên làm mốc; số của `V221` nằm ở §5.

> **fp16 đã bị bỏ.** Nhánh fp16 (và toàn bộ log cũ của nó — ba bug, số đo, vụ tràn dải số) nằm trong
> **git history** ở tên `FP16_TRACKING.md`, và phần kết luận vẫn được giữ ở [`RUNS.md`](RUNS.md) §8–§12.
> File này chỉ còn mô tả **trạng thái đang chạy**.

## 1. dtype policy — đúng 2 mode, và vì sao không còn fp16

| `dtype` | chọn gì |
|---|---|
| `bf16` (mặc định) | bf16 **chỉ khi `bf16_native()`** (compute capability ≥ 8, tức tensor core bf16 **thật**); card không có ⇒ **ÉP về fp32** kèm lý do in ra |
| `fp32` | eager fp32 — tái tạo đúng số học `sow-ternary` |

`resolve_dtype()` trong trainer là chỗ duy nhất quyết định. Nó **không bao giờ** chọn fp16, và từ
2026-10-21 nó **không hỏi `torch.cuda.is_bf16_supported()` nữa** mà hỏi `bf16_native()` (compute
capability ≥ 8) — xem ghi chú dưới.

> ⚠️ **`auto` đã bị bỏ, và bf16 mô phỏng bị từ chối (2026-10-21).** Từ torch ~2.9
> `is_bf16_supported()` tính **cả bf16 mô phỏng**, nên nó trả `True` trên **sm_75** — đúng vì thế run
> T4 `sow-math-fp32-epoch1` gắn nhãn "fp32" lại train bằng **bf16** suốt 10.638 bước (`RUNS.md §14.2`).
> Nay `dtype` chỉ có `bf16`/`fp32`: xin `auto` ⇒ `SystemExit` (kèm lý do), xin `fp16` ⇒ `SystemExit`, và
> trên T4 mode `bf16` **bị ép về fp32**.
>
> Hệ quả đã biết và có ý thức: **T4 mất đường bf16 + fused** (đo 2,54–2,65 kt/s) và chỉ còn fp32
> (**1,67 kt/s** ở bsz 8; OOM ở bsz 12), tức 1 epoch ~24 h thay vì ~15 h. Chọn đúng dtype thay vì chọn
> nhanh; số đo cả hai đường ở [`BENCH.md`](BENCH.md). `use_fused` và `head_bf16` **tự tắt** khi resolve
> ra fp32 (2 dòng in ra).

**Vì sao bỏ fp16:** dải số 5-bit của nó không chứa nổi residual stream (đi tới ~3e4 qua độ sâu; nhánh
channel-mix `relu(k)²@v` khuếch đại). Forward fp16 lệch fp32 **6–42 % (hidden) / 18–54 % (logits)**: đủ
để gradient hỏng, loss đứng rồi tăng, và **cả 3 epoch fp16 đầy đủ kết ở 0/500** dù master sạch. bf16 có
exponent 8-bit như fp32 nên không tràn — **kể cả bản mô phỏng chạy trên T4**: đo thật ở 44,9 % một epoch
đã **103/118 = 87,29 % in-range** (`BENCH.md §3`).

## 2. Số đo thật — RTX 3060 (sm_86), L12/D768/V65536, ctx 512, corpus thật

Bảng đầy đủ (mọi tổ hợp `micro_bsz` × `grad_cp` × `ce_chunk`, cả 3060 lẫn Kaggle T4): **[`BENCH.md`](BENCH.md)**.
Các điểm chính:

| nhánh | `micro_bsz` | `grad_cp` | kt/s | peak VRAM |
|---|---|---|---|---|
| **bf16 fused** | 12 | False | 8,90 | 9,14 GB |
| **bf16 fused** | **18** | False | **9,30–9,34** | 11,85 GB |
| bf16 fused | 20 | False | **OOM** | — |
| bf16 fused | 12 | **True** | 7,16 | 4,01 GB |
| bf16 fused | 32 | True | 7,61 | 4,97 GB |
| fp32 eager | 4 | False | **4,03** | 8,23 GB |
| fp32 eager | 16 | True | 3,68 | 5,43 GB |

⇒ **bf16 nhanh hơn fp32 +132 %**; **`grad_cp` tốn 19–23 %** kt/s khi VRAM còn chỗ; kt/s **bão hoà ở bsz
16–18**; `ce_chunk` 2048 > 1024 (4096 OOM ở bsz 18).

Planner dự bsz12 bf16 9,18 GB — đo 9,14 GB (planner là **ước lượng thành phần**, không fit từ điểm đo).

`test_sow_math_fp32.py`: **148/148 PASS** trên 3060 (con số này lớn lên cùng test; §12 — bốn việc ở §7 cộng
trục `bench_grad_bucket_mb` — hiện có **40** phép kiểm, 11 trong đó cho trục mới; §13 — 7 phép kiểm cho
dòng header rác trong `train_log.csv` mà epoch §20 RUNS phát hiện. Tại mốc §5/§6 là 79/79).
§0 kiểm chính sách dtype: bf16 → fp32 khi card không có tensor
core thật, `auto`/`fp16` bị từ chối — và phép kiểm đó mô phỏng được card T4 trên máy bất kỳ). §7 (quan
trọng nhất) chạy **fused vs eager, cùng trọng số, cùng batch, 3 batch**: loss lệch **2,2e-4**, grad từng
tham số lệch tối đa **3,6 %** — phần lệch là do bf16, không phải sai kernel.

## 3. Ba bài học còn giá trị (đã bắt ở giai đoạn fp16, vẫn ghim bằng test)

1. **Hai kernel recurrence KHÔNG nhận cùng một `w`.** Kernel fp32 (`2.0/sow-math`) nhận
   `w_sow = -softplus(-raw) - 0.5`; kernel bf16 (port từ `rwkv7_clampw_v3`) nhận **`raw`** và clamp bên
   trong. Đưa sai `w` cho sai kernel → **mọi gradient NaN** (không phải "học chậm hơn"). `test_sow_math_fp32.py`
   §3 ghim cả hệ thức đúng (`bf16_kernel(raw) == fp32_kernel(w_sow)`) **và** khẳng định ghép sai thì khác.
2. **`atomicAdd(float2*)` là sm_90+** nên nguồn upstream không build được cho sm_86 — phải thay bằng hai
   atomic thành phần. Chi tiết + log lỗi: [`kernels/README.md`](kernels/README.md).
3. **LayerNorm/GroupNorm bị PyTorch buộc cùng dtype giữa input và weight.** `run_norm()` nâng input lên
   fp32 rồi hạ kết quả về dtype compute — đúng như `torch.autocast` làm, và giữ weight/bias làm master
   fp32 cho AdamW. Nhờ vậy norm ở nhánh bf16 khớp **chính xác** nhánh fp32.

Bài học phương pháp: **loss là thước đo tồi** — một run vẫn "loss giảm đều" trong khi master đã hỏng.
Nên mọi khẳng định ở đây được kiểm bằng **so tensor** với một reference độc lập, và trainer luôn in dòng
`[ternary:*]` (một scale b1.58 bị đảo sẽ khiến mọi code = 0 và backbone thành residual thuần — trông y hệt
một run khoẻ mạnh).

## 4. Hạn chế đã biết

- **Planner chỉ là ước lượng thành phần**, chưa fit từ điểm đo — ở bsz 12 nó dự 9,18 GB và đo được
  9,14 GB, nhưng nó **không thay được `bench_bsz`** khi cần chốt `micro_bsz` cho một card cụ thể.
- **`fused` vs `eager` chưa được đối chiếu trên sm_75.** Trên T4 8 kernel bf16 **biên dịch và chạy được**
  (đã đo tốc độ: 2,54–2,65 kt/s, không NaN), nhưng phép kiểm “cùng trọng số ⇒ cùng loss + cùng grad”
  (§7 của `test_sow_math_fp32.py`) mới chạy trên **sm_86**. Muốn dùng fused trên T4 thì nên chạy lại §7 ở đó.
- **Kaggle bỏ qua `machineShape=NvidiaL4`** ⇒ vẫn cấp T4, nên **chưa có điểm đo bf16 tensor-core thật**
  (chỉ có trên 3060 local).
- **`use_fused=True` buộc dtype bf16** (kernel là bf16-only) — trainer tự tắt `use_fused` nếu không.
- **`grad_cp` là chi phí thuần về tốc độ** (−19…−23 %) khi VRAM còn chỗ ⇒ mặc định `False`.
- **`cache_codes`** khoá theo `(w.data_ptr(), w._version, dt)`; đúng trong một bước, `_version` tăng ở
  mọi ghi tại chỗ nên cache cũ không thể sống qua một bước optimizer.
- **Số hạng L2Wrap không có trong loss báo cáo** của kernel fused (kernel chỉ trả CE). Trainer cộng bù
  bằng `0,5e-4·mean(max_logit²)` từ `max_vals` để ba nhánh so được với nhau — gradient thì kernel đã
  tính sẵn.
- Còn **~40 % thời gian bước** nằm ở phần elementwise chưa gộp (profiler v3).

## 5. Vocab compaction — `emb`+`head` từ 52,7 % xuống 0,2 % số param (2026-10-23)

**Vấn đề.** `vocab_size=65536` hardcode; `emb` (V×C) và `head` (C×V) **untied** ⇒ 100,66 M / 191,08 M
param (**52,7 %**), và số hạng CE-chunk của planner tỉ lệ thẳng với V. Nhưng corpus ADD_base_8M chỉ chạm
**220 id phân biệt** — lại **rải rác** (`min 0`, `max 41.693`, 41.474 id dưới max không bao giờ dùng), nên
"hạ `vocab_size` xuống max+1" chỉ vét được 36 % và **không** phải một con số. Đo mất đúng một lệnh:
`np.bincount` trên `.bin`.

**Cơ chế.** `scripts/vocab_usage.py` (read-only trên corpus) histogram `.bin`, union id mà tokenizer sinh
ra trên `eval_data/*.jsonl`, rồi ghi **`data_pkg/vocab_map.npz`** (3,6 KB — `np.savez_compressed`). Trainer
đọc map **trước `build_model`** nên `emb`/`head` và mọi con số resident/planner đều đúng cỡ:

| mode | khi nào | làm gì |
|---|---|---|
| `prefix` | `max_id+1 ≤ 16384` (đã vét ≥ 75 % bộ nhớ vocab) | `vocab_size = max_id+1`, **id đi thẳng**, không remap, không file phụ |
| `compact` | ngược lại (**đây là ca thật**) | `fwd[65536]` renumber về `0..D-1`, `inv[D+1]` để decode, `UNK = D`; `vocab_size = D+1 = 221` |

Remap nằm ở **đúng một chỗ** khi train — `Sampler._load` (x và y cùng đi ra từ buffer đó) — và ở biên
encode/decode của eval/infer (`decode_id`). Loader được **inline** trong trainer vì Kaggle script kernel là
**một file** (cùng lý do phần ternary ở trên bị inline), kèm **bản sao trong [`sow_math_vocab.py`](sow_math_vocab.py)**;
§10 của test ghim hai bản **khớp nhau** để không trôi.

**Số đo — V65536 → V221 (`191.084.544` → `90.760.704` param), 3060, `grad_cp=False`, corpus thật:**

| nhánh | `micro_bsz` | kt/s | peak VRAM | so với V65536 |
|---|---|---|---|---|
| bf16 fused | 12 | **11,37** | **7,14 GB** | 8,90 kt/s · 9,14 GB ⇒ **+27,7 % · −2,00 GB** |
| bf16 fused | 20 | 11,90 | 10,78 GB | (V65536 OOM ở 20) |
| fp32 eager | 8 | 6,52 | 8,53 GB | 4,03 kt/s (bsz 4) · V65536 **OOM ở bsz 8** |
| fp32 eager | 12 | **6,78** | **12,02 GB** | V65536 **OOM** |

Static (master fp32 0,36 + AdamW 0,73) = **1,09 GB** thay vì 2,29 GB. Planner: bf16 dự 7,17 / **đo 7,14**;
fp32 dự 12,24 / **đo 12,02**. Loss đầu **5,4609** ≈ `log(221) = 5,398`. Slope fp32 ≈ **0,87 GB/bsz** ⇒
trên budget 15,0 GB: bsz12 ≈ 12,0 · bsz14 ≈ 13,8 · bsz15 ≈ 14,6 ⇒ **`grad_cp` không còn cần cho bsz 12–14**.
§17.4 (2×T4, fp32, bsz 8) đo 11,87 GB ⇒ cùng bsz nay **−3,3 GB**.

**Kết quả phụ (miễn phí):** `.pth` **764 → 363 MB**, `ckpt_latest.pt` **2,3 → 1,09 GB**, và `.pth` compact
nặng ~1/2 nên copy/attach nhanh hơn.

**An toàn — cái gì đã ghim:**

- head init gain `0,5·√(V/C)` **và** mẫu số softmax đổi ⇒ **trajectory khác mốc 118/500**; đây là
  config mới, đã chấp nhận và re-validate bằng **cổng exact-match**, không phải bằng loss.
- `_GUARD_FATAL` thêm `vocab_map_sha` ⇒ resume với map **khác** là FATAL kể cả khi `vocab_size` trùng.
- Map làm từ corpus khác ⇒ **FATAL** (`corpus_tokens` phải khớp tổng token `.bin`): map renumber sai id thì
  loss vẫn "khoẻ" mà model học được **đúng không gì**.
- Eval/infer **bỏ qua** map khi `vocab_size ≠` số row `emb` ⇒ checkpoint 65536 cũ nằm cạnh map compact
  vẫn chạy y như trước (đã test).
- `ADD_base_test.jsonl` có **0 id ngoài corpus** ⇒ cổng chính không sinh UNK; `ADD_en_base_test` có 363 id
  ngoài ⇒ thành UNK (probe transfer, không phải cổng).
- Cổng 500 câu chạy trên **checkpoint compact thật** (run 3 phút, 197 bước): chạy trọn, bucket **118 in-range
  / 382 ngoài** **y hệt §18.1** ⇒ token hoá/đề bài không đổi.
- `test_sow_math_fp32.py`: **79/79 PASS tại mốc này** (§10 mới: loader inline == module, `inv(fwd)` round-trip, UNK,
  sai corpus → FATAL, `prefix` → không remap, resume guard theo `vocab_map_sha`).

**TRẦN CỦA HƯỚNG NÀY: không còn đòn VRAM "an toàn" nào.** Sau shrink, peak là **activations** (9,9/12,0 GB =
**83 %**) chứ không phải state. Đã đo hết các knob còn lại và chúng đều ~0:

| knob | đo được | kết luận |
|---|---|---|
| `ce_chunk` 1024→6144 | 6,80 → 6,77 kt/s, VRAM **12,02 GB phẳng** | head 221 cột ⇒ CE chỉ ~1 ms, chunk chỉ là overhead |
| `AdamW(fused=True)` | 22,0 vs **22,0 ms**/step | = 0 (torch đã dùng `foreach`) |
| breakdown step (fp32 bsz12) | fwd 41 % · bwd 56 % · opt 2 % · clip 0 % · loss 0,1 % · data 0 % | **96–97 % là fwd+bwd**, không cắt được gì an toàn |
| code-transient `int8`/`pack2` | đã bật `int8` (−255 MB); `pack2` còn −64 MB nhưng +14 ms/sweep | không đáng |

Đòn cấu trúc còn lại là **shard optimizer state (ZeRO-1)** cho `nproc=2` — **đã implement 2026-10-24** sau
cờ `zero_opt` (mặc định **False**). Chỉ shard **8 B state của AdamW**, không shard master/fp32 weight, nên
static `1,09 → 0,73 GB/GPU` ở V221 (`4 + 8/2 B/param`) — **không** phải 0,55 (con số đó cần shard cả master,
tức FSDP `SHARD_GRAD_OP`, mà kiến trúc `forward_features` không hợp — xem note DDP trong trainer). Ở V65536
static `2,29 → 1,53 GB/GPU`, đủ đưa fp32 bsz 12 từ **15,05 (over 15,6) về 14,28 (vừa)**. Toán y hệt, kiểm
bằng test bit-for-bit (`test_sow_math_fp32.py §11`: một bước shard 2 mảnh == một bước AdamW thường, lệch
`0.0e+00`). Cái giá: **thêm** một all-gather param mỗi bước (`4·P B`, tức 0,36 GB ở V221 / 0,76 GB ở V65536)
lên trên all-reduce gradient đang có — **đã đo trên 2×T4 thật** (`BENCH.md §2c`): `param_checksum` hai rank
khớp 6 chữ số và peak VRAM **−0,36 GB ở mọi điểm** (đúng `4·P/2`), nhưng ở `grad_cp=False` nó **mất ~10–11 %
kt/s** và **không mở thêm `bsz` nào** ⇒ **ở V221 giữ `zero_opt=False`**; nó chỉ đáng khi VRAM mới là ràng
buộc (V65536, nơi bsz 12 fp32 15,05 → 14,28 GB). Planner (`predict_peak_gb`) và bảng `--plan` đã tính cả số
hạng này.

Còn lại để đổi VRAM chỉ có `grad_cp` (10,14 → 0,30 GB, giá 19–23 % kt/s) hoặc model nhỏ hơn. Bảng
`--plan` nay in thêm lưới **`micro_bsz × grad_cp`** cho chính cfg đang xét, và `bench_bsz`/`bench_grad_cp`
đo lưới đó trên card thật (đây là bảng "(c)" để chốt `micro_bsz` cho run epoch).

**Hạn chế:** map gắn với **corpus** (corpus khác ⇒ chạy lại `scripts/vocab_usage.py`); chỉ có nghĩa cho
corpus **hẹp** (ADD — corpus world dùng đủ vocab thì auto chọn `prefix` hoặc vô dụng); `meta.json`/`sow_math_prepare.py`
vẫn khai `vocab: 65536` (map là sidecar, meta không đổi).

**Map phải đi cùng corpus tới runner — nếu không, run lặng lẽ quay về V65536.** Runner **không có `data_pkg/`
local** (Kaggle) thì `find_vocab_map()` không thấy gì và `vocab_size` giữ 65536, tức mất sạch phần lợi mà
**không** có gì báo lỗi. Account dùng cho run epoch — `thongminhyeunu` (**account 6**) — **không tạo được
dataset** (`RUNS.md §17.2`), nên corpus đi đường `hf_hub_download`; map theo đúng đường đó:
`data_pkg/vocab_map.npz` đã đẩy lên **`tritueviet/sow-math`** (`sow_math_data.py upload --only data_pkg`,
`upload_folder` chỉ gửi file mới — 3,59 kB), và `hf_fetch()` nay tải **best-effort** map đó về **cùng
snapshot dir** với `.bin` — đúng chỗ `find_vocab_map()` glob tới (`dirname(data_file)/vocab_map.npz`). Repo
revision cũ chưa có map chỉ in **một dòng** rồi chạy V65536, **không** sập. Đã kiểm local trên chính đường
`hf_fetch`: map nằm cạnh `.bin` trong snapshot, load ra `compact 221`, sha `3d817e1edcb3`, và `corpus_tokens`
khớp 145.479.034.

## 6. Việc tiếp theo

1. **Chấm xong run T4 phiên 1** ✅ — `sow-math-fp32-epoch1` complete ở 65,36 M token (44,9 % epoch):
   **103/500 = 20,60 %**, in-range **103/118 = 87,29 %**, loss 0,903 (`BENCH.md §3`,
   [`runs/kaggle-bf16-ep1-eval-bitnet.txt`](runs/kaggle-bf16-ep1-eval-bitnet.txt)).
2. **Chạy nốt epoch đó bằng cấu hình nhanh** — `use_fused=True · grad_cp=False · micro_bsz=24` ⇒
   **2,65 kt/s** thay vì 1,61 (**+65 %**), 1 epoch 15,3 h = 2 phiên thay vì 3. Lệnh: `BENCH.md §5`.
   (Nối tiếp checkpoint cũ thì phải giữ nguyên cấu hình cũ — chúng khác dtype/kernel.)
3. **Đối chiếu fused vs eager trên sm_75** trước khi tin fused trên T4 (§4).
4. **A/B full epoch** giữa bf16 fused và tham chiếu `sow-ternary` fp32 — chấm bằng `sow_math_eval.py`
   (exact-match, tách in-range/extrapolation) chứ không chỉ so loss. ✅ **Xong 2026-10-22**: 1 epoch trên
   **2×T4** (`nproc=2`, fp32, per-GPU bsz 8) = 118/500 = **23,60 %**, in-range **118/118 = 100 %**, loss
   0,8859 — trùng khớp tham chiếu dense fp32 (118/500, 118/118) và `sow-ternary` (0,885). 4,34 kt/s,
   9,32 h/epoch, 1 phiên. Xem [`RUNS.md §17.4`](RUNS.md).
5. Gộp nốt phần elementwise còn để eager (~40 % thời gian bước). Đây là đòn **duy nhất** còn lại cho
   nhánh fp32 (T4): đường fp32 **không dùng kernel fused** (8 kernel là bf16-only) nên cả bước là eager —
   profile fp32 bsz12 ở §5 cho **fwd 41 % + bwd 56 %**. Port kernel sang fp32 là dự án riêng, và fp32 GEMM
   không có tensor core nên lợi ích không rõ.
6. **Chốt lại cấu hình epoch sau vocab compaction (§5)** — 2×T4, fp32, `micro_bsz` **12/GPU** (đúng bằng
   default hiện tại), `grad_cp=False`: **bỏ workaround bsz 8** của §18, vì V221 chỉ dùng 12,02 GB ở bsz 12
   (V65536 mới OOM). Chạy `--bench_bsz 12,14` trên chính T4 để chốt (slope ~0,87 GB/bsz ⇒ trần ~15), nối
   tiếp bằng `warmup_tokens` (không phải `warmup_steps`) khi đổi bsz, rồi **chấm lại cổng 500 câu** — kỳ
   vọng in-range vẫn ~118/118 vì operand ≤ 999 đều nằm trong corpus nên không id nào thành UNK.
   **⏳ Đang chạy (2026-10-23):** kernel `thongminhyeunu/sow-math-vocab-bench` — account 6, `NvidiaTeslaT4`,
   `nproc=2`, `dtype=fp32`, `bench_bsz=8,10,12,14`, `resume=none`, `hf_token` (repo corpus là private). Mục
   đích: xác nhận **`[vocab] map compact: vocab_size 65536 -> 221` xuất hiện trong log Kaggle** (tức map
   thật sự tới được runner) **và** đo VRAM/kt/s **thật của T4** với V221 — mọi số ở §5 là của 3060. Đọc
   bằng `python3 scripts/kg.py --account 6 log thongminhyeunu/sow-math-vocab-bench`; số chốt `micro_bsz`
   rồi mới push run epoch (`exit_tokens=144949248` như §18) để chấm lại cổng.

## 7. Bốn việc ngày 2026-10-24 — comms, batch, TF32, RAM (**đã đo**, số ở `BENCH.md §1b`)

Bốn việc này sinh ra từ một lần review toàn bộ trainer; (1) và (2) là hai nửa của một việc (communication
+ kiểm hữu hạn). **Ba việc đầu giữ nguyên hành vi cũ byte-for-byte ở mặc định** (`accum_steps=1`,
`tf32=False`, bucket hoá cho kết quả **bit-for-bit** với vòng per-param cũ); việc thứ tư chỉ đổi cách đọc
file, không đổi giá trị token. **Đã đo trên RTX 3060 `nproc=1`, V221, 6 warmup + 30 bước tính giờ, CV
0,0–0,4 %** (bảng đầy đủ + cách đo ở `BENCH.md §1b`): (2) **−27,6 ms/bước**, (3) accum **−6…−9,5 % kt/s
cho −42…−57 % VRAM** cùng global batch, (4) tf32 **+13,2…+17,7 % kt/s VRAM không đổi**, (5) preload
**+0,45 % — trong nhiễu**. **Chỉ riêng (1) là không đo được ở đây**: `world=1` thì `all_reduce_grads`
về sớm, không có collective nào để gộp — phía *lời* cần 2×T4 và **nay có arm để đo trong đúng một session**
(`bench_grad_bucket_mb=0,32`), phía *giá* đã đo (xem (1)).

**Epoch thật đầu tiên trên code này đã xong** (khởi động 2026-10-24 ~23:51, account 7 `phamlong123`,
`sow-math-v221-epoch1`, `micro_bsz=6 · nproc=2 · accum_steps=1 · tf32=False` = đúng §5 BENCH):
**23.592 bước · 144.949.248 token · `skipped=0` · 364,9 phút · 6,64 kt/s · val_loss 0,8865**, hai rank
in `param checksum` **giống nhau từng chữ số** (`24460.174912`), và **cổng 500 câu = 119/500 (in-range
118/118)** — tốt hơn hai epoch V65536 tham chiếu (RUNS.md §17.4: 118/500, §18.1: 117/500) trong khi rẻ hơn
~3 giờ. **Bốn việc ở §7 không làm hỏng số học.** Chi tiết + bảng ở **`RUNS.md §20`**. Run đó **không** đo
được lời của bucket hoá: `bench_bsz` phải trống thì run mới là train.
Thứ duy nhất epoch đó tìm ra là một **defect không đụng số học**: `train_log.csv` có dòng header thứ hai
rơi giữa file, vì **mọi rank** cùng mở file (`open("a")` báo `tell()==0` khi file còn rỗng, tức là trước
lần flush đầu của rank 0). Đã sửa — handle chỉ mở trên rank 0 — và ghim bằng **§13** của test.
`test_sow_math_fp32.py`: **148/148 PASS** (§12: 40 phép kiểm cho đúng bốn việc ở §7, 11 trong đó cho trục
`bench_grad_bucket_mb`; §13: 7 phép kiểm cho dòng header rác vừa sửa).

**(1) Bucket hoá all-reduce gradient (`grad_bucket_mb=32`).** Trước: một vòng lặp `dist.all_reduce`
**trên từng tham số** — V221 có **399 tensor có grad** (90.710.784 fp32 = 363 MB), phần lớn 768 float ⇒
399 collective liên tiếp, mỗi cái là một lần khởi động kernel NCCL đã trả phí xong trước khi kịp chuyển
3 KB. Nay: `torch._foreach_copy_` dồn grad của một bucket vào **một flat buffer duy nhất** (max-bucket
numel), `all_reduce` SUM, `div_` world, rồi `foreach_copy_` trả về từng `p.grad`. **32 MB ở V221 = 12
collective cho cả model, không phải 1** — toàn bộ grad 363 MB không nhét nổi vào một buffer 32 MB, và đó
là lý do buffer phải là scratch dùng lại chia lát chứ chạy theo vòng bucket.

**Phía giá đã đo (3060, `nproc=1`): gather+scatter = 4,45–4,71 ms/bước và gần như phẳng theo cap** —
`8 MB → 49 bucket · 4,71 ms`, `32 MB → 12 · 4,47 ms`, `128 MB → 3 · 4,45 ms`. Nên 32 MB là đúng chỗ gập:
128 MB chỉ đổi 12→3 collective với ~4× RAM, 8 MB trả ~4× collective để tiết kiệm 22 MB không đáng.
**Phía lời chưa đo ở local** (cần 2 GPU) nhưng **đã có arm để đo trọn trong một session**:
`bench_grad_bucket_mb=0,32` — `0` = một collective **per parameter** (đúng vòng lặp của commit cũ, đi qua
`_flat_buckets(ps, 0)`), `32` = mặc định; summary in `bucket=32MB vs one collective per param … +x % kt/s
(từ ms)` cho từng điểm. Không so old/new bằng **hai session** vì kt/s T4 giữa session lệch 9,6–17,3 %
(`BENCH.md §2c`) — dải nhiễu đó to hơn chính hiệu ứng cần đo. Mặc định của trục là `""` (bench cũ không
đổi từng chữ số), và ở `nproc=1` nó gập về một điểm **kèm lý do in ra**, vì `all_reduce_grads` về sớm.

Layout bucket được quyết định **một lần** là có chủ ý (quyết định lại giữa chừng = hai rank lệch nhau một
collective = treo), nên bench **phải** gọi `reset_grad_buckets()` giữa hai arm; thiếu nó thì arm thứ hai
âm thầm dùng lại layout của arm đầu và phép so sánh không đo cái gì cả. Test §12 ghim cả nửa sai: đổi cap
mà không reset ⇒ **số collective không đổi**, reset ⇒ đúng số collective và grad vẫn bit-exact.

Buffer là **một scratch dùng chung chia lát**, không phải buffer riêng mỗi bucket — bản riêng rẽ tốn
`P·4 B = 363 MB` và **hoàn lại đúng phần** mà ZeRO-1 (`zero_opt`) tiết kiệm. Kiểm bằng test §12: mỗi tham
số nhận `(grad_mình + grad_bạn)/2` **bit-for-bit**, cả ở 32 MB (1 collective) lẫn 4 KB (mỗi tham số một
collective, biên lát cắt đi qua giữa buffer). Cũng ghim: hai rank **phải đồng ý** số tham số có grad —
một cái `p.grad` mất trên một rank biến collective kế thành **treo**, không phải sai số ⇒ `SystemExit`.

**(2) `clip_grad_norm_` thay cho vòng kiểm `isfinite` trên từng tham số.** ~400 lần
`if not tensor.isfinite().all()` là ~400 lần **GPU→CPU sync** cài vào giữa stream phát lệnh. Nay chỉ có
**một scalar**: `total_norm` do `clip_grad_norm_` trả về. Lý do nó đủ: NaN/inf lọt vào bất kỳ grad nào
thì sống sót qua tổng bình phương ⇒ `total_norm` không hữu hạn; và khi đó `clip_coef = max_norm/(nan+eps)`
là nan, `nan < 1` là `False` ⇒ **clip không nhân gì vào master**. Bước vẫn bị bỏ như cũ qua
`all_ranks_true(...)` (quyết định skip phải được ** cả hai rank đồng ý** — một rank skip mà rank kia
step thì hai replica phân kỳ và mọi allreduce sau đó trộn hai model khác nhau).

**Số đo (3060, `nproc=1`, 3 blocks xen kẽ old/new để drift không thành lời giả):** vòng isfinite cũ +
clip = **32,13 ms/bước** (fp32 `bsz 8`) và **32,99 ms** (bf16 `bsz 12` fused); đường mới = **4,52 / 4,70 ms**.
⇒ **tiết kiệm 27,6–28,3 ms/bước ≈ 4,1–4,4 % thời gian bước**, trong đó clip tự nó ~4,5 ms còn **27,6 ms là
stall đồng bộ thuần**. Phép đo này **không cần 2 GPU** (khác (1)), và 399 là số tensor có grad nên nó là
thuộc tính kiến trúc, không đổi theo card — chỉ **độ dài mỗi stall** là phải đo lại trên T4.

**(3) `accum_steps` — gradient accumulation.** Đây là đòn **duy nhất** tăng global batch mà không phải
trả `grad_cp` (25–33 % kt/s, `BENCH.md §2c`) và không phải nhét micro-batch to hơn vào VRAM: peak VRAM
và kt/s đi theo `micro_bsz`, **chỉ batch là lớn lên**. `tokens_per_step = ctx·micro_bsz·nproc·accum` ⇒
lịch theo **token** (`warmup_tokens`, `exit_tokens`) tự đúng, không phải pin lại. Một số chi tiết dễ sai
đã ghim bằng test §12:

- con trỏ dữ liệu là **`base*accum + ia`** với `base` = số bước đã hoàn thành ⇒ accum=2 · bsz 2 đọc
  **đúng** các cửa sổ mà một bước bsz 4 đọc, không trùng không hổng (test so tensor từng dòng).
- `(loss / accum).backward()`: mỗi micro là mean trên `ctx·bsz` token, các micro cùng cỡ ⇒ tổng của
  `accum` mean-chia-`accum` **chính là** mean của batch toàn cục (kiểm: grad accum=2 ≡ grad bsz×2).
- `clear_code_cache()` gọi **một lần mỗi optimiser step**, không mỗi micro-batch: cache mã ternary khoá
  theo `(data_ptr, _version, dt)` và không có ghi nào của optimizer xen giữa ⇒ dùng lại là hợp lệ, và
  đó chính là phần lời của `cache_codes`.
- `bad` được **agree từng micro-batch trước khi backward** — nếu một rank thoát vòng mà rank kia còn đi
  tiếp vào `all_reduce_grads`, nhóm treo.
- `lv = loss_sum / accum` (thay vì echo `loss_report` của micro cuối) để loss EMA/`[train]` là mean của
  cả bước; `batch`/`next_eval_batch` đếm **số bước hoàn thành**, nên `val_every` không đổi ý nghĩa.
- resume: `accum_steps` vào `_GUARD_WARN` (đổi batch shape là hợp lệ nhưng phải nói ra), và
  `tokens_per_step` của checkpoint cũ nhân với `saved.get("accum_steps", 1)`. Một key **không tồn tại**
  trong checkpoint thì **không** bị báo là "đã đổi" — không có note giả cho `.pt` đời cũ.

**Số đo (3060, fp32-ép, `nproc=1`, cùng global batch):** bật một bậc accum = **−6…−9,5 % kt/s** đổi lấy
**−42…−57 % VRAM** (`bsz 12·accum 1` 915,3 ms · 11,72 GB → `bsz 6·accum 2` 973,7 ms · **6,81 GB**;
`bsz 8·accum 1` → `bsz 4·accum 2` −6,8 % cho −38 %). Nhánh bf16 cũng vậy (`bsz 9·accum 2` chỉ −3,3 % cho
−39 %). Đối chiếu với (đòn cũ): `grad_cp` lấy **−29,2 %** kt/s cho −72 % VRAM ⇒ **accum rẻ hơn grad_cp ở
mọi bậc**, và `accum` + `grad_cp` chồng lên nhau gần như miễn phí (+1,0 %). accum **không phải xấp xỉ**:
`bsz 6·accum 2` vs `bsz 12·accum 1` trên model thật cho loss **1,34525 bằng nhau**, `norm_rel_grad` giữa
hai aggregate gradient **3,01e-04**. Câu hỏi còn mở là trên T4: `bsz 6 × accum 2` (global 12.288, ~6,8 GB)
thay `bsz 12 × accum 1` (12,02 GB) — `bench_accum` in sẵn dòng so sánh đó.

**(4) `tf32=False` — cờ mới cho nhánh fp32.** T4 (sm_75) có tensor core **TF32** (10-bit mantissa,
exponent như fp32): 32,5 vs 8,1 TFLOPS, tức là con đường tốc độ duy nhất còn lại của nhánh fp32 mà
**không** cần port 8 kernel bf16 sang fp32 (`FP32_TRACKING §6.5`). Rộng hơn cả mantissa của nhánh bf16
mà repo đã chấp nhận (8-bit, lệch grad tối đa 3,6 % ở `test §7`), **nhưng vẫn không phải số học fp32
gốc** ⇒ mặc định **tắt**, bật ra `True` chỉ khi compute thực sự fp32 (yêu cầu trên nhánh bf16 in đúng
một dòng "NOT applied"). Kiểm thử: `§12` ghim cơ chế tắt/mở từ chối, và trên card có CUDA đo TF32 chỉ
là **làm tròn** kết quả fp32 (tương đối > 0 và < 1e-2), không đổi độ lớn. **Cờ này là per-process**, nên
`apply_tf32(cfg)` chạy trong `train()` trên **mọi rank** — `resolve_dtype()` chạy ở parent DDP sẽ đặt cờ
cho process sai.

**Số đo (3060, fp32-ép): +13,2…+17,7 % kt/s, VRAM không đổi ở cả 7 điểm** (`bsz 4/6/8/12 × accum 1`, và
`bsz 3/4/6 × accum 2`). Hai hệ quả đáng giữ:
- **Cộng được với `accum`, không đánh đổi**: độ lợi tf32 lớn hơn thuế accum, nên `bsz 6·accum 2·tf32`
  (7,4 kt/s · **6,81 GB**) vẫn **nhanh hơn** `bsz 12·accum 1` fp32 không cờ (6,7 · 11,72 GB).
- **Không bit-for-bit, và loss sẽ không bao giờ báo**: một bước thật trên model V221 (cùng trọng số, cùng
  batch) có loss lệch **7,98e-07**, mean grad cosine **0,999997**, `norm_rel_grad` **8,56e-04** — nhưng
  `worst_rel_grad` **per-tensor tới 2,83e-02** (9,10e-02 ở `bsz 8`). Một độ lệch có hệ thống vào hướng
  cập nhật vẫn đi qua mặt được cửa loss 1e-6 ⇒ **chỉ cổng 500 câu là trọng tài**, đúng như nhánh bf16 đã
  từng phải trả giá bằng cả một cổng eval.

**(5) Corpus preload (mặc định, cap 2 GiB).** `Sampler` đọc `.bin` bằng `np.memmap` ⇒ mỗi `get_batch`
là một phát **page fault ngẫu nhiên** trên ổ, và `BENCH.md §2c` ghi nhận kt/s **không tái lập giữa các
session (9,6–17,3 %)** trong khi peak VRAM tái lập tới từng 0,01 GB. Sampler `epoch` thăm các cửa sổ theo
**hoán vị**, tức là đọc ngẫu nhiên — đúng cái pattern tệ nhất với page cache. Nay corpus ≤ 2 GiB (ADD
291 MB) đọc thẳng một lần bằng `np.fromfile` và in ra mất bao lâu; vượt cap vẫn memmap như cũ. Giá trị
token **bit-identical** giữa hai đường (test §12), nên nếu kt/s session vẫn nhiễu thì **đây không phải
nguyên nhân** — đó chính là phép thử để loại nó.

**Số đo (3060): không mua gì, và đó là kết quả đúng như cơ chế.** Bốn run **xen kẽ** on/off tại
`bsz 8 · fp32`: 631,7/636,9 ms (preload) vs 634,8/639,6 ms (memmap) ⇒ **+0,45 %, trong nhiễu**; bf16
`bsz 12`: 545,5 vs 548,0 ms (**+0,5 %**). Lý do rất vật lý: corpus **291 MB đã nằm sẵn trong page cache**
của machine 15 GB, nên `np.fromfile` chỉ chuyển tiền trả từ `get_batch` sang `setup`. Cái nó mua là
**cache lạnh** (Kaggle: file đi qua layer network-backed, và RAM bị chính activation + scratch chèn ép),
cái nó tốn là **+291 MB RAM thường trực**. Vế tốn **đã đo trên T4** (`RUNS.md §20.1`, epoch thật:
`preloaded into RAM in 0.1s, 291 MB`, `kt_s` median **6,66** nằm trong dải bench §2c ⇒ không có page-fault
nào phải trả); vế mua thì **không**, vì chính `hf_fetch` đã đọc file một lần trước khi sampler chạy.
Mặc định bật nhưng không được tính là một thắng.

**Chưa làm, và vì sao:** overlap all-reduce với backward (hook — va đúng lý do repo không dùng DDP:
model chạy qua `forward_features`, hook không bắt được grad), `torch.compile` (graph break quanh kernel
torch extension + model đang chạy được), recompute chọn lọc cho Cmix (đã có `grad_cp` toàn phần để đo
trước), AdamW 8-bit (đổi optimizer state = đổi cả trajectory, cần cổng 500 câu chứ không phải test
tensor), và fp32 port của 8 kernel fused (dự án riêng).
