# Lịch sử chạy — sow-math (2.1)

Cập nhật: 2026-10-17. Mọi số dưới đây là **đo thật**; log gốc nằm trong [`runs/`](runs/).

Máy local: **RTX 3060 12 GB (sm_86)**, torch 2.7.0+cu126, nvcc 12.4.
Data: `tritueviet/sow-math` → `data_pkg/math_add8m.bin`, 145.479.034 token uint16
(sha256 `a6ee78dd…`, trùng bản của `2.0/sow-math`).

---

## 1. A/B ba nhánh (bsz 4, ctx 512, 30 bước)

Cùng máy, cùng data, cùng seed. Mục đích: tách “lãi của fp16” khỏi “lãi của gộp kernel”.

| nhánh | first loss | loss @30 | kt/s | peak VRAM | log |
|---|---|---|---|---|---|
| fp32 eager (≡ bản tham chiếu) | 11,2444 | 5,308 | 4,15 | 8,2 GB | — |
| fp16 eager | 11,2444 | 5,396 | 6,56 | 6,7 GB | [`runs/local-3060-bsz4-fp16-eager.csv`](runs/local-3060-bsz4-fp16-eager.csv) |
| **fp16 fused** | 11,2444 | 5,384 | **8,08** | **5,3 GB** | [`runs/local-3060-bsz4-fp16-fused.csv`](runs/local-3060-bsz4-fp16-fused.csv) |

fp16 một mình **+58 %**; gộp kernel thêm **+23 %**; tổng **+95 %** so với fp32 eager.

## 2. Bench `micro_bsz` trên corpus thật

| `micro_bsz` | token/step | kt/s | ms/step | peak VRAM | token / 8 h |
|---|---|---|---|---|---|
| 6 | 3.072 | 10,29 | 298 | 6,15 GB | 296 M |
| 8 | 4.096 | 11,38 | 360 | 6,96 GB | 328 M |
| 10 | 5.120 | 11,73 | 436 | 7,76 GB | 338 M |
| **12** | **6.144** | **12,33** | **498** | **8,57 GB** | **355 M** |

## 3. Run thật #1 — `lr_init=6e-4`: **phân kỳ**

```
bsz 12, ctx 512, lr 6e-4, warmup 267, fused fp16
step  920  loss 1,3385  lr 5,99e-04   8,1 M token
step 1520  loss 1,3445  lr 5,96e-04   9,3 M token
step 1620  loss nan    lr 5,96e-04  10,0 M token   <- chết
```

Loss **tăng dần** trước khi nổ ⇒ phân kỳ do lr, không phải inf ngẫu nhiên. Khớp
`2.0/sow-math/EXPERIMENTS.md` E6 và chú thích `lr_init=2e-4` trong `sow_math_train_v3.py`.
Log: [`runs/local-3060-bsz12-lr6e-4-diverged.csv`](runs/local-3060-bsz12-lr6e-4-diverged.csv).

Sau khi chết, `[ternary:final]` in `-1=0.00% 0=0.00% +1=0.00%` — master đã thành NaN. Đây là lý do
dòng `[ternary]` không thể bỏ: đường loss một mình không phân biệt “học xong” với “đã chết”.

## 4. Run thật #2 — `lr_init=2e-4`: sạch

```
bsz 12, ctx 512, lr 2e-4 → 2e-5, warmup 267, fused fp16
2.167 bước · 13.314.048 token · 21,8 phút · 10,45 kt/s · 8,57 GB
loss 11,2411 → 1,2947 (EMA)   ·   không có bước non-finite nào
```

Dừng bằng SIGTERM theo yêu cầu (đã checkpoint sạch). Log:
[`runs/local-3060-bsz12-lr2e-4.csv`](runs/local-3060-bsz12-lr2e-4.csv).

**Chấm test trên checkpoint 5,0 M token** (giữa run, `--bitnet`):

```
exact-match  0/200 = 0,00%
  in-range ±999      0/50
  extrapolation     0/150
[quant] ternarized 72 backbone matrices | blocks.0.att.key: -1=33,8% 0=32,4% +1=33,8%
```

**Đọc đúng: 0 % ở đây là kỳ vọng, không phải bug.** 5,0 M token = **3,4 % của một epoch**; task này là
học thuộc bảng (mỗi phép thử đúng một lần trong 8 M dòng), nên 3,4 % dữ liệu thì model mới chỉ học
được *khuôn* — nó trả về cùng một đáp án (`-157`) cho mọi câu. Bản tham chiếu đạt 23,6 % tổng /
**100 % in-range** sau **1 epoch đầy đủ (145,5 M token)**. Muốn so được thì phải chạy đủ epoch.

## 5. Kaggle (T4 16 GB, sm_75)

| | |
|---|---|
| Dataset | <https://www.kaggle.com/datasets/tritueviet/sow-math-add8m-data> — 277 MB nén / 290.958.068 B, private |
| Smoke | <https://www.kaggle.com/code/tritueviet/sow-math-fp16-smoke> — T4, bsz 8, 150 bước, lr 2e-4 |
| Run 1 epoch | <https://www.kaggle.com/code/tritueviet/sow-math-fp16-epoch1> — T4, bsz 12, `exit_tokens=145479034`, lr 2e-4, `time_budget_min=500` |
| Kết quả | cả hai **complete** — xem mục 6 bên dưới |

Cấu hình đã bake vào kernel (script kernel không có argv):

```
smoke=False · micro_bsz=12 · ctx_len=512 · fp16=True · use_fused=True · head_fp16=True
lr_init=2e-4 · lr_final=2e-5 · warmup_steps=267 · grad_cp=False
exit_tokens=145479034 (1 epoch, TỔNG tích luỹ) · time_budget_min=500 · ckpt_every_min=30
grad_fp32=True · skip_nonfinite=True
```

Lấy kết quả sau khi tắt máy:

```bash
cd 2.1/sow-math
python3 scripts/kg.py --account 1 status tritueviet/sow-math-fp16-epoch1
python3 scripts/kg.py --account 1 watch  tritueviet/sow-math-fp16-epoch1 --interval 300
python3 scripts/kg.py --account 1 output tritueviet/sow-math-fp16-epoch1 -o kernel_out_epoch1
python3 scripts/kg.py --account 1 log    tritueviet/sow-math-fp16-epoch1
```

`output` sẽ tải về `train_log.csv`, `ckpt_latest.pt`, `sow-math-fp16-final.pth`. Chấm điểm:

```bash
python3 sow_math_eval.py --weights kernel_out_epoch1/sow-math-fp16-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
python3 sow_math_eval.py --weights kernel_out_epoch1/sow-math-fp16-final.pth \
    --test eval_data/bucket_1digit.jsonl --bitnet
```

⚠️ Quota Kaggle: **30 h/tuần/account**. Một epoch trên T4 ước ~4–5 h (3060 đo 12,33 kt/s ⇒ 3,3 h;
T4 cùng tensor core fp16 nhưng băng thông thấp hơn). Log kernel **không xem được khi đang chạy**
(`output`/`log` trả 404 tới khi complete) — giữa phiên chỉ theo dõi được `status` + `timeUsed`.

---

## Ghi chú kỹ thuật đã sửa trong phiên này

| sửa | vì sao |
|---|---|
| `grad_fp32=True` | grad **weight** của lớp ternary tích luỹ fp32. `dw = Σ_{B·T} dy·xq` là tổng 6.144 số hạng; một phần tử inf trong fp16 làm AdamW `m/√v = nan` và master chết vĩnh viễn |
| `skip_nonfinite=True` | loss/grad non-finite ⇒ in `[nan] step N` và **bỏ qua** bước, không `opt.step()`. Một batch hỏng giá 6.144 token; chết thì mất cả phiên. Đã thấy hoạt động thật |
| kernel source ghi idempotent | trước đó mỗi run ghi lại `.cu` làm đổi mtime ⇒ ninja rebuild cả 4 extension (~3,5 phút) dù cache còn nguyên |
| `cuda_src` nằm trong `TORCH_EXTENSIONS_DIR` | để `TORCH_EXTENSIONS_DIR=...` thật sự tái dùng kernel giữa các `out_dir` |
| `run_norm()` | LayerNorm/GroupNorm chạy fp32 rồi hạ về fp16 — PyTorch buộc input và weight cùng dtype, và norm là phần nhạy số học; cũng giữ weight/bias làm master fp32 |


---

## Trạng thái lúc dừng phiên (2026-10-17 23:50)

- Run local: **dừng sạch** bằng SIGTERM theo yêu cầu — 2.167 bước / 13.314.048 token / loss 1,2947,
  checkpoint ở `out_real_lr2e4/ckpt_latest.pt` (gitignored).
- Data local: `2.0/sow-math/data_pkg/math_add8m.bin` (dùng chung, không copy sang 2.1).
- Kaggle: dataset đã upload; `sow-math-fp16-smoke` và `sow-math-fp16-epoch1` đều **queued**.
  Chúng là việc đầu tiên cần làm ở phiên sau: lấy `output` rồi chấm exact-match.
- Repo: `2.1/` mới (chưa commit) + `README.md` gốc đã cập nhật index.


---

## 6. Kết quả Kaggle T4 (đã complete)

### Smoke — PASS

```
GPU T4 (sm_75) · bsz 8 · 150 bước
first_loss 11,246 → 1,352   ·   7,26 kt/s   ·   peak VRAM 7,0 GB
[ternary:final] -1=34,40% 0=31,29% +1=34,31%      <- quantiser sống
LOSS DECREASING: OK
```

⇒ **8 kernel fp16 biên dịch và chạy đúng trên sm_75.** T4 chậm hơn 3060 (~7,3 vs 11,4 kt/s ở bsz 8),
đúng như dự đoán vì băng thông bộ nhớ thấp hơn.

### Run 1 epoch — hoàn tất nhưng **58 % số bước bị bỏ**

```
23.679 bước · 145.483.776 token · 161,1 phút · 8,89 kt/s · loss 11,2411 → 2,055
nhưng: [nan] ... skipped (14.100 total)      <- 14.100 / 23.679 = 59,5 %
[ternary:final] -1=33,99% 0=31,93% +1=34,08%  <- master KHÔNG hỏng
```

Mốc thời gian của các bước skip:

| bước | token | chuyện gì |
|---|---|---|
| 4.350 | 26,7 M | skip lẻ đầu tiên (1) |
| 8.620 | 52,9 M | skip thứ 2, rồi 8.795 trở đi gần như liên tục |
| ~9.900 | 60,8 M | **mọi** bước đều skip; loss đứng ở 2,055 |
| 23.679 | 145,5 M | hết `exit_tokens` → dừng |

### Chấm test — **0/500 = 0,00 %**, model không dùng được

```
--bitnet       : 0/500 (in-range 0/118, extrapolation 0/382) · pred = ''
--fp32-eval    : 0/40  · pred = '- - - - - - - - - - - - - - - - - - - - - - - -'
```

`pred=''` / toàn dấu `-` ⇒ checkpoint thoái hoá, **không phải** lỗi lượng tử ternary (bỏ ternary vẫn
hỏng). Vì vậy kết quả test của run này **không dùng để kết luận gì về fp16** — nó là hệ quả của việc
run bị kẹt từ 60 M token.

### Nguyên nhân các bước skip — đo được, không phải đoán

Load chính checkpoint đó rồi chạy một forward với hook từng module
(`/tmp/.../diag2.py`, log ở `runs/kaggle-ep1-skip-diagnosis.txt`):

```
[weights] max|w| = 8.018 · any non-finite: False        <- master SẠCH
residual stream (input LayerNorm của block 9) = 738      <- rất lớn
CmixFn out (relu(k)^2 -> value)              = 11.530    <- fp16 max là 65.504
blocks.10.ln1  in 750 ok → out 4,07 ok
blocks.10.ln2  in **nan** → out nan                      <- NaN xuất hiện trong att của block 10
blocks.11.*    nan · ln_out nan · hidden nan · CE nan
```

Chuỗi suy luận:

1. **Master weight sạch** (max 8,0, không inf) — nên đây không phải “lr làm nổ weight”.
2. **Dải fp16 bị đẩy tới hạn.** Residual stream ~**750** trong khi LayerNorm chỉ chuẩn hoá *đầu vào*
   của nó (~4), nên các nhánh đóng góp rất lớn. Nhánh lớn nhất là **channel-mix với `relu(k)²`**:
   bình phương là bậc hai, output đo được **11.530** — chỉ cần |k| ≈ 300 là `k²` vượt 65.504 (max fp16).
3. Khi một tensor fp16 thành `inf`, mọi thứ sau nó thành `nan` (LayerNorm của `inf` = `inf-inf`), và
   loss/grad non-finite.
4. `skip_nonfinite` **không step** ⇒ master không bị đầu độc (đó là lý do `[ternary:final]` vẫn
   34/32/34), nhưng **cũng không có cách tự thoát**: model đứng nguyên tại trạng thái sắp tràn, nên
   mọi batch sau đều tràn tiếp. Đây là hạn chế đã biết của guard: nó *cứu* run khỏi hỏng, không *chữa*
   run bị kẹt.

Đúng như cảnh báo có sẵn trong upstream RWKV-7 `train.py`:
*“you are using fp16 (might overflow). Try bf16 / tf32 for stable training.”*

### Hướng sửa (chưa làm)

1. **Scale trước khi bình phương** trong fused cmix: `act = s²·(relu(k)/s)²`, gấp `1/s²` vào epilogue —
   giữ mọi thứ fp16 mà không đổi toán. Đây là cách rẻ nhất và đúng chỗ (chính `act` là chỗ tràn).
2. Hoặc cho `act` (và `y` của recurrence) mang **fp32** trong kernel, hạ dtype sau GroupNorm.
3. Hoặc chuyển đường compute sang **bf16** (cùng dải số với fp32) — nhưng T4 sm_75 không có tensor core
   bf16, nên chỉ hợp với 3060/Ampere trở lên.
4. Guard nên **khôi phục từ checkpoint gần nhất** khi gặp non-finite liên tiếp, thay vì đứng yên.


---

## 7. Retrain với `act`/`y` fp32 (sau khi sửa tràn fp16)

| | |
|---|---|
| Kernel | <https://www.kaggle.com/code/tritueviet/sow-math-fp16-epoch1b> |
| Cấu hình | T4 · bsz 12 · 1 epoch (`exit_tokens=145479034`) · lr 2e-4 → 2e-5 · warmup 267 |
| Sửa so với run trước | `act` (cmix) + `y`/`dy` (recurrence) **fp32**, `x`/`grad_x` của lnx fp32; thêm `max_skip_steps=200` để fail-fast |
| Kết quả | **complete** — hết skip nhưng **vẫn 0/500**, xem §8 |

Kỳ vọng ban đầu: hết hiện tượng 14.100 bước non-finite. **Đã hết thật (0 bước non-finite).** Nhưng
điểm test không nhích — xem §8, kết quả này quan trọng hơn con số `0 skip`.

---

## 8. `epoch1b` — hết skip nhưng test **vẫn 0/500** (kết quả âm)

| | |
|---|---|
| Train | <https://www.kaggle.com/code/tritueviet/sow-math-fp16-epoch1b> |
| Eval | <https://www.kaggle.com/code/tritueviet/sow-math-fp16-scoring> (chấm trên chính output của run trên, gắn output kernel làm data source) |
| Train, đo thật | 23.679 bước · 145.483.776 token · **422,8 phút** · 5,82 kt/s · **0 bước non-finite** |
| `[ternary:final]` | -1=33,56% 0=32,84% +1=33,60% (master sạch) |
| Test `--bitnet` (500 case) | **0/500 = 0,00 %** · in-range 0/118 · extrapolation 0/382 |
| Test `--fp32-eval` (500 case) | **0/500 = 0,00 %** |

**Quỹ đạo loss đi lên trở lại:** 11,2411 → **1,2239** ở step 500 (3,1 M token) → 1,2679 (6,1 M) →
**2,2491** ở step 5.000 (30,7 M) → 1,9077 (61 M) → 2,3197 (92 M) → **2,2722** cuối. Loss khớp đà đi
xuống lúc đầu, rồi **đảo chiều tăng** sau ~3 M token và phẳng ở ~2,27. Đó là dấu hiệu thoái hoá từ từ,
không phải “chưa học đủ”.

**Đây là kết quả âm, không phải under-train.** Bản tham chiếu dense `2.0/sow-math` sau đúng 1 epoch
được **118/500 = 23,60 %**, trong đó **in-range 118/118 = 100,00 %** (mọi fact đã thấy trong train đều
đúng). Nhánh fp16 đạt **0/118 trên chính những fact đó**.

**Không phải lỗi quantiser:** `--fp32-eval` (trọng số master thô, bỏ hẳn fake-quant ternary) cũng
0/500. Trọng số master sau 1 epoch đã hỏng, chứ không phải ternary hoá làm mất thông tin. Output là
kiểu thoái hoá lặp khuôn, không phải nhiễu ngẫu nhiên:

```
--bitnet    : pred='-'  /  '?'
--fp32-eval : pred='? ?\n\n\n\n ? ?\n\n\n\n ? ? …'   (lặp tới hết 24 token)
```

**Đã kiểm bằng `test_sow_math_fp32.py` (local, RTX 3060): 37/37 PASS.** Riêng §7 — fused vs eager,
cùng trọng số cùng batch, 3 batch — cho loss lệch 2,20e-04 và **grad từng tham số lệch tối đa
0,009**, đúng bằng 0,9 % đã ghi ở `FP32_TRACKING.md` **trước** bản vá. Vậy 8 kernel không sai và giả
thuyết “bản vá fp32 làm hỏng backward” **bị bác bỏ**. §8 (`embed_kernels.py --check`) cũng sạch
(9 kernel, bản nhúng không cũ); §1–§6 (quantiser, STE linear, quy ước decay, recurrence fp16-vs-fp32,
a_gate/vres_gate/cmix, CE+L2Wrap) đều PASS.

Cần đọc đúng phạm vi của §7: nó chứng minh `fused == eager`, mà **cả hai đều là fp16**. Nó *không*
chứng minh fp16 == fp32. Nên thủ phạm còn lại là **chính dải số fp16** (activation + residual stream
vẫn fp16), không phải kernel. Phép thử dứt điểm: A/B 1 epoch cùng data giữa `fp16=False use_fused=False`
(fp32 eager) và fp16 — nếu nhánh fp32 ra điểm tốt thì đây là “giá của fp16”, còn bug thì đã bị loại.

Chấm lại epoch1b **không cần tải checkpoint về**: `scripts/make_eval_kernel.py` sinh một kernel eval
self-contained (nhúng eval code + tokenizer + test case, ~0,5 MB sau gzip) và `kg.py push … --kernel-source`
gắn thẳng output của run train làm data source. Log chấm: [`runs/kaggle-ep1b-eval.txt`](runs/kaggle-ep1b-eval.txt).

---

## 9. Nguyên nhân model hỏng — **residual stream chạy trốn khỏi dải fp16**

Đo trên chính checkpoint `epoch1b` (tải về local) và trên một run train lại local có gắn máy đo.

**a) Loại trừ bug code.** `test_sow_math_fp32.py` **37/37 PASS**, chạy trên đúng source kernel đã train
epoch1b (sha256 của cả 8 `.cu` trùng khít với `torch_ext/cuda_src/` trong output Kaggle — đã so). Toán
của `2.0/sow-math` và `2.1` **giống hệt từng dòng**, chỉ khác dtype. Nên biến duy nhất là fp16.

**b) Residual bùng nổ theo cấp số nhân qua độ sâu.** Forward fp32 của checkpoint epoch1b, `max|x|` mỗi
block:

```
b0=63  b1=66  b2=68  b3=79  b4=87  b5=116   <- phẳng
b6=311 b7=911 b8=3056 b9=10792 b10=15232 b11=31568   <- ×3 mỗi block
```

Thủ phạm là nhánh **channel-mix** (`relu(key@x)² @ value`): input của nó luôn O(1) (đã qua LayerNorm —
`in_max` 2,5–8 ở *mọi* block) nhưng **output** đi từ **60 (b0) → 24.938 (b11)**. Bình phương làm output
phụ thuộc bậc hai vào `key@x`, nên chỉ cần `key`-row-norm lớn lên 3,3× (1,02 → 3,33) là output lớn lên
hàng trăm lần — và nó lại được **cộng thẳng vào residual**.

**c) Ở mức 3,1×10⁴ fp16 chỉ còn ~3 chữ số (ULP = 16).** Hệ quả đo được: forward fp16 lệch fp32

```
hidden rel diff  6–42 %      logits rel diff  18–54 %
```

tức *chính forward dùng để lấy gradient sai hàng chục phần trăm*, không phải chỉ kém chính xác ở dạng
làm tròn.

**d) Loss đứng đúng lúc residual bùng nổ.** Train lại local (fp16 fused, bsz 12, lr 2e-4 — đúng cấu
hình epoch1b), có gắn máy đo residual:

```
step 500 (3,1M token)  loss 1,2045   max|x|    55,6
step 550 (3,4M token)  loss 1,2423   max|x|   209,5    <- ×3,8 trong 300k token
step 700 (4,3M token)  loss 1,2548   max|x|   536,5
step 900 (5,5M token)  loss 1,2314   max|x|  1057,0    <- rồi phẳng; epoch1b đi tiếp lên 2,27
```

Loss khớp epoch1b từng mốc (1,2239 @ step 500; 1,2679 @ 1000).

⇒ **Nguyên nhân: đường compute fp16 không đủ dải số cho model này.** Không phải kernel (đã kiểm 37/37),
không phải lr (đã hạ 6e-4 → 2e-4), không phải ternary (fp32-eval cũng hỏng) — mà là **residual + output
của channel-mix vượt xa vùng fp16 còn 3 chữ số**, forward lệch fp32 >40 %, gradient hỏng, loss đứng rồi
tăng, weight cuối cùng thoái hoá (0/500, CE 2,26).

## 10. Fix — `residual_fp32`

`residual_fp32=True` (mặc định mới): **residual stream giữ fp32**, chỉ operand của GEMM/kernel mới hạ
fp16. Cụ thể trong `Block.forward`, `x` ở lại fp32, `x_attn`/`x_ffn` (kernel trả fp16) được `.float()`
trước khi cộng; input mỗi nhánh (đã qua LayerNorm, O(1)) mới `.half()`. Nghĩa là phép cộng quyết định
residual **không bao giờ làm tròn ở đúng thang của residual** (ULP 16 ở 3×10⁴), trong khi phần tốn thời
gian (GEMM, kernel) vẫn fp16 → vẫn giữ được tensor core.

Đặt `residual_fp32=False` để tái tạo graph all-fp16 cũ (mọi số ở §3–§8 là của graph đó).

Giới hạn đã biết: output của kernel vẫn là fp16, nên **bản thân số hạng cộng** vẫn bị lượng tử ở
ULP/giá trị ≈ 0,06 % ở 25.000 — nhỏ hơn nhiều so với việc cả residual bị làm tròn ở ULP 16. Nếu run
`residual_fp32` vẫn không hội tụ thì bước tiếp theo là cho kernel trả `y`/`act` fp32 (đã có tiền lệ ở
§7), chứ không phải hạ tiếp lr.

## 11. `epoch1c` (`residual_fp32`) — loss tốt hơn hẳn, **vẫn 0/500**

| | |
|---|---|
| Train | <https://www.kaggle.com/code/tritueviet/sow-math-fp16-epoch1c> |
| Eval | <https://www.kaggle.com/code/tritueviet/sow-math-fp16-scoring-c> |
| Train, đo thật | 23.679 bước · 145.483.776 token · 456,9 phút · 5,35 kt/s · **0 bước non-finite** |
| loss cuối | **1,889** (epoch1b: 2,27) — tức `residual_fp32` **có** cải thiện |
| `[ternary:final]` | -1=33,95% 0=32,18% +1=33,87% (master sạch) |
| Test | **0/500** ở cả `--bitnet` lẫn `--fp32-eval` (pred lặp một token: `- - - -` / `= = = =`) |

⇒ Fix đúng một phần (loss giảm 0,38) nhưng **chưa đủ**. Log: [`runs/kaggle-ep1c-eval.txt`](runs/kaggle-ep1c-eval.txt).

### Vì sao vẫn chưa đủ — so thẳng với tham chiếu ternary fp32

`sow-ternary-math8m` (`son-of-wall/sow-ternary/TRACKING.md`) là **cùng model, cùng data `ADD_base_8M`,
cùng `micro_bsz=12`, cùng `warmup_steps=267`, cùng 1 epoch**, chỉ khác *fp32 thay vì fp16*:

| | ternary **fp32** (`sow-ternary-math8m`) | ternary **fp16** (`epoch1c`) |
|---|---|---|
| loss cuối | **0,885** | **1,889** |
| in-range | **118/118 = 100 %** | **0/118 = 0 %** |
| lr | **6e-4 → 6e-5** | 2e-4 → 2e-5 |

Hai điều rút ra, và điều thứ hai là cái đã bị bỏ sót:

1. **Loss phân biệt được ở đây** (0,885 vs 1,889) — nên model `epoch1c` đang **underfit**, không chỉ
   lệch số học. (Chỗ dễ đọc nhầm: run `sow-ternary` *kia* — bộ chữ tiếng Anh — có loss cuối 1,875 mà
   vẫn 98,6 %; loss chỉ so được trong *cùng* một task/data.)
2. **2.1 đang chạy ở lr thấp hơn tham chiếu 3×.** `lr_init=6e-4` phân kỳ ở ~11 M token trên graph
   **all-fp16** (epoch1 tiền sử, xem §3), nên 2.1 hạ xuống 2e-4. Nhưng `residual_fp32` đã bỏ đúng cái
   cơ chế gây phân kỳ đó, nên **6e-4 có thể đã chạy được** — và đây là biến duy nhất còn khác tham chiếu.

## 12. `epoch1d` — `residual_fp32` + lr của tham chiếu (6e-4 → 6e-5)

Giữ nguyên `epoch1c`, chỉ đổi `lr_init=6e-4 lr_final=6e-5` (đúng lịch của `sow-ternary-math8m`). Một
biến, như cách cả ba nhánh đã làm. Nếu loss về ~0,9 và in-range > 0 thì kết luận là: **dải số fp16 chỉ
ép được lr xuống**, chứ không phải fp16 sai về nguyên tắc.

---

## 13. 2026-10-20 — fp16 nghỉ, port sang bf16, và run T4 fp32 1 epoch

### 13.1 Đổi gì trong code (và vì sao)

fp16 bị bỏ hẳn: dải số 5-bit của nó không chứa nổi residual stream của model (§9: ~3e4 qua độ sâu,
forward lệch fp32 6–42 %/18–54 %), nên **cả ba epoch fp16 đầy đủ đều 0/500**. bf16 có exponent 8-bit
của fp32 nên không tràn — nhưng **T4 (sm_75) không có tensor core bf16**, nên trên Kaggle T4 đường
đúng là **fp32**. Đó là toàn bộ lý do tồn tại của `dtype`.

| | |
|---|---|
| 8 kernel fused | **port fp16 → bf16** (`kernels/sow_*_bf16.*`). Nguồn upstream RWKV-v7 vốn đã là bf16 (`rwkv7_*_bf16_v5`/`*_v1`), nên bản mới = upstream bf16 + 4 deviation độc-lập-dtype (atomicAdd `float2*` sm_90-only → hai atomic thành phần; `y`/`dy`/`act` giữ fp32; bỏ `PYBIND11_MODULE`; `TORCH_LIBRARY` cho `l2wrap_ce`). `diff` giờ **không còn dòng dtype nào**. Bản fp16 đã **xoá khỏi tree** (còn trong git history) — chi tiết [`kernels/README.md`](kernels/README.md) |
| `dtype` policy | `auto` (mặc định) / `bf16` / `fp32`. `auto` → bf16 nếu `torch.cuda.is_bf16_supported()`, **ngược lại fp32**. Card không có bf16 + xin `dtype=bf16` ⇒ **in lý do rồi rơi về fp32**, không bao giờ rơi về fp16. `dtype=fp16` ⇒ **SystemExit** |
| Bỏ cái bẫy | trước đây `use_fused=True` + `fp16=False` **âm thầm ép `fp16=True`**; nay kernel fused (bf16-only) **tự tắt** khi dtype resolve không phải bf16 |
| Đổi tên (hết `fp16`) | `sow_math_train_fp16.py` → **`sow_math_train_fp32.py`** · `sow_math_fp16_quant.py` → **`sow_math_fp32_quant.py`** · `test_sow_math_fp16.py` → **`test_sow_math_fp32.py`** · `FP16_TRACKING.md` → **`FP32_TRACKING.md`**. Weights ra `sow-math-{dtype}-final.pth` |
| Test | `test_sow_math_fp32.py`: **43/43 PASS** — thêm **§0** kiểm luôn dtype policy (auto→bf16/fp32, bf16 thiếu → fp32, fp16 bị từ chối); các §1–§7 đổi sang bf16. *(Trạng thái §13; nay §0 viết lại theo policy mới — 44/44 PASS, xem §14.5)* |
| Tài liệu | `README.md` (2.1 + gốc), `kernels/README.md`, `FP32_TRACKING.md` viết lại theo hiện trạng bf16/fp32; nội dung fp16 cũ nằm trong git history |

### 13.2 Đo local RTX 3060 (sm_86), ctx 512, corpus thật

| nhánh | `micro_bsz` | `grad_cp` | kt/s | peak VRAM | loss `11,24…` → |
|---|---|---|---|---|---|
| **bf16 fused** | 12 | False | **8,27** | 9,1 GB | 5,257 (@30) |
| fp32 eager | 12 | True | 3,52 | 5,3 GB | 4,193 (@40) |
| fp32 eager | 4 | False | 3,67 | 8,2 GB | 5,305 (@30) |

Planner dự bsz12 bf16 9,18 GB — đo 9,14 GB. §7 fused-vs-eager (bf16, cùng trọng số/batch, 3 batch):
loss lệch **2,2e-4**, grad từng tham số lệch tối đa **3,6 %**.

### 13.3 Run T4 — `sow-math-fp32-epoch1` (đang chạy)

| | |
|---|---|
| Kernel | <https://www.kaggle.com/code/tritueviet/sow-math-fp32-epoch1> |
| Preset | `python3 scripts/push_fp32_epoch1.py` (ghim sẵn toàn bộ cấu hình bên dưới) |
| Dataset | `tritueviet/sow-math-add8m-data` |

```
dtype=auto            -> T4 sm_75, bf16_supported=False -> resolve ra fp32 (và tự tắt fused)
```
> ⚠️ **Dòng trên SAI — xem [§14](#14-2026-10-21--bench-thật-số-đo-và-kết-quả-phiên-1).** Trong image Kaggle
> hiện tại (`torch 2.11.0+cu128`) `is_bf16_supported()` trả `True` cả trên sm_75, nên run này resolve ra
> **bf16** và chạy **bf16 eager ở 1,61 kt/s**, không phải fp32. Phần cấu hình còn lại vẫn đúng:

```
use_fused=False · head_bf16=False · micro_bsz=12 · ctx 512 · grad_cp=True   (6144 tok/step)
lr_init=6e-4 · lr_final=6e-5 · warmup_steps=267          <- ĐÚNG lịch của sow-ternary-math8m
exit_tokens=145479034 (1 epoch, TỔNG tích luỹ) · time_budget_min=690 · ckpt_every_min=20
resume=none · machine-shape=NvidiaTeslaT4
```

Đây là **A/B dứt điểm** mà §8 nêu: cùng model, cùng data, cùng 6144 tok/step, cùng lr như tham chiếu
`ternary fp32` — biến duy nhất còn lại là dtype. Kỳ vọng: nếu fp16 mới là thủ phạm thì nhánh fp32 phải
về ~0,9 / in-range ≫ 0.

**Lấy log + chấm điểm (chạy sau khi `status` = `complete`):**

```bash
cd 2.1/sow-math
python3 scripts/kg.py --account 1 status tritueviet/sow-math-fp32-epoch1
python3 scripts/kg.py --account 1 output tritueviet/sow-math-fp32-epoch1 -o kernel_out_fp32_epoch1
#   -> train_log.csv, ckpt_latest.pt, sow-math-fp32-final.pth, kernel.log
python3 sow_math_eval.py --weights kernel_out_fp32_epoch1/sow-math-fp32-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
python3 sow_math_eval.py --weights kernel_out_fp32_epoch1/sow-math-fp32-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --fp32-eval
# chấm không cần tải checkpoint: scripts/make_eval_kernel.py + kg.py push --kernel-source
```

**Nếu session 1 chạm `time_budget_min` (11,5 h) mà chưa hết epoch** (T4 fp32 ~2,5–3 kt/s ⇒ 1 epoch
≈ 14–16 h ⇒ cần 2 phiên): push lại y nguyên kernel, gắn output phiên 1 làm data source và đổi
`resume` sang auto để nối từ `ckpt_latest.pt`:

```bash
python3 scripts/kg.py --account 1 push tritueviet/sow-math-fp32-epoch1 \
    <bản .py đã bake CFG> --dataset tritueviet/sow-math-add8m-data \
    --kernel-source tritueviet/sow-math-fp32-epoch1 --machine-shape NvidiaTeslaT4
# (override resume="" để find_resume_ckpt quét /kaggle/input/**/ckpt_latest.pt)
```

> Log kernel **không đọc được khi đang chạy** trên Kaggle (`output`/`log` trả 404 tới khi complete) —
> giữa phiên chỉ theo dõi được `status`. Toàn bộ lý do phải "log đầy đủ": lần sau mở `train_log.csv`
> trong `kernel_out_fp32_epoch1/` là có đủ loss / lr / kt/s / token / VRAM / phút.

---

## 14. 2026-10-21 — bench thật, số đo, và kết quả phiên 1

Phiên này **không train** — chỉ **đo** (local 3060 + 3 kernel bench trên Kaggle) rồi **chấm** checkpoint
của §13.3. Bản tổng hợp đầy đủ: [`BENCH.md`](BENCH.md).

### 14.1 Phiên 1 của §13.3 — **complete**, và chấm được

| | |
|---|---|
| Đo thật | 10.638 bước · **65.359.872 token** (44,9 % epoch) · 690,1 min · **avg 1,61 kt/s** · VRAM 5,2 GB |
| Loss | 11,2411 → **0,903** (EMA) |
| `[ternary:final]` | −1=33,20 % 0=33,64 % +1=33,16 % (master sạch) |
| **Chấm `--bitnet`** | **103/500 = 20,60 %** · in-range ±999 **103/118 = 87,29 %** · ngoài ±999 **0/382** |
| Chấm `--fp32-eval` | 0/500 — bỏ ternary thì master thô không phải model (QAT), không phải dấu hiệu hỏng |
| Log | [`runs/kaggle-bf16-ep1-eval-bitnet.txt`](runs/kaggle-bf16-ep1-eval-bitnet.txt) · output ở `kernel_out_fp32_epoch1/` (gitignored) |

**Đây là kết quả dương đầu tiên của nhánh này:** ở **44,9 % một epoch** đã **87,29 % in-range**. Tham
chiếu dense `2.0/sow-math` sau **1 epoch đầy đủ**: 118/500 = 23,60 %, in-range 118/118. Nhánh fp16
(§1–§12) ở **cùng mốc** là 0/500. Loss 0,903 so với 0,885 của `sow-ternary` ⇒ đang đúng đà.

### 14.2 Nhưng dtype thực tế **không phải fp32**

Log phiên này in `[dtype] resolved bf16 (bf16_supported=True, sm_75)`: từ torch ~2.9,
`torch.cuda.is_bf16_supported()` tính **cả bf16 mô phỏng** nên trả `True` trên sm_75. Câu “T4 ⇒ fp32”
trong §13 **hết đúng** (image Kaggle đã đổi), và A/B “fp32 vs fp16” thực chất là **bf16 vs fp16**.

### 14.3 Đo lại trên chính T4 đó — bf16 **nhanh hơn** fp32, và cấu hình của §13 là bản chậm nhất

Hai kernel bench trên Kaggle (`sow-math-bench-t4`, `sow-math-bench-t4-fp32`), corpus thật, ctx 512:

| `dtype` | `use_fused` | `head_bf16` | `grad_cp` | bsz | kt/s | peak VRAM |
|---|---|---|---|---|---|---|
| bf16 | **True** | True | False | 12 | 2,54 | 9,14 GB |
| bf16 | **True** | True | False | **24** | **2,65** | 14,55 GB |
| bf16 | True | True | False | 32 | **OOM** | — |
| bf16 | False | True | False | 12 | 2,16 | 11,16 GB |
| bf16 | False | **False** | False | 12 | 2,01 | 11,16 GB |
| **fp32** (ghim) | False | False | False | 8 | **1,67** | 11,87 GB |
| **fp32** (ghim) | False | False | False | 12 | **OOM** | — |

⇒ Trên T4 bf16 nhanh hơn fp32 **+59 %** (2,65 vs 1,67 kt/s), và fp32 còn **OOM** ở bsz 12. Còn cấu hình
§13 đang chạy — `use_fused=False` + `head_bf16=False` + `grad_cp=True` — chỉ **1,61 kt/s**: cùng bsz 12
chỉ cần `use_fused=True` là **+58 %**. Đo trên 3060 (bf16 tensor core thật): 9,30–9,34 kt/s ở bsz 18, và
`grad_cp` tốn **19–23 %**.

### 14.4 Đổi gì trong repo phiên này

| | |
|---|---|
| Thêm | [`BENCH.md`](BENCH.md) — bản tổng hợp số đo + tham số khuyến nghị theo từng card |
| Sửa | README, `FP32_TRACKING.md`, §13.3 ở trên: câu “T4 ⇒ fp32” ⇒ “T4 chạy bf16 mô phỏng, và đó vẫn là đường **nhanh hơn**; muốn arm fp32 thì phải ghim `dtype=fp32`” |
| Sửa | bảng “Đo thật” trong README/`FP32_TRACKING.md`: số cũ (`bf16 8,27 kt/s`) là một lần đo duy nhất ở bsz 12 — nay là cả đường cong |
| `CFG` | **giữ `micro_bsz=12`** (batch tham chiếu 6.144 tok/step cho cả ba nhánh); nhanh nhất theo đo là 18 (3060) / 8 (T4 fp32), truyền qua CLI hoặc preset |
| Mã nguồn | `resolve_dtype()` — xem §14.5 |
| Chưa kiểm | `fused` vs `eager` trên **sm_75** (tốc độ thì đã đo, số học thì chưa đối chiếu) |

### 14.5 Đổi `resolve_dtype()`: bỏ `auto`, chỉ còn `bf16`/`fp32`, T4 bị ép fp32

Số ở §14.2 là một cái bẫy chứ không phải một con số thú vị: **`dtype=auto` đã chọn sai**. Nên code đổi,
không phải chỉ tài liệu:

| | |
|---|---|
| Bỏ `auto` | `_DT_CHOICES = ("bf16", "fp32")`. Xin `dtype=auto` ⇒ `SystemExit` kèm lý do. Nó che mất việc run đang đi đường nào |
| Bỏ luôn `fp16` khỏi danh sách mode | Xin `dtype=fp16` ⇒ `SystemExit` (dải số 5-bit làm mọi epoch ra 0/500, §1–§12) |
| Gate mới | `bf16_native()` = **compute capability ≥ 8**. Không hỏi `torch.cuda.is_bf16_supported()` nữa, vì từ torch ~2.9 hàm đó tính **cả bf16 mô phỏng** và trả `True` trên sm_75 — đúng cái đã đánh lừa run §13.3 |
| Hệ quả | `dtype=bf16` trên **T4 (sm_75) bị ÉP về fp32** kèm lý do in ra; `use_fused` **và** `head_bf16` tự tắt (2 dòng in). Default `CFG["dtype"]` = `"bf16"` |
| Test | §0 của `test_sow_math_fp32.py` viết lại: **44/44 PASS** — có phép kiểm **mô phỏng card T4** (monkeypatch `bf16_native` về `False`) nên khẳng định này chạy được trên mọi máy |

**Cái giá, ghi lại để không quên:** bf16 mô phỏng trên T4 đo được **2,54–2,65 kt/s**, fp32 **1,67** ⇒
trên T4 mất **+59 %** thời gian (1 epoch ~24 h thay vì ~15 h) và **8 kernel fused không còn dùng được ở
T4**. Đổi lại: `bf16` từ nay có đúng một nghĩa — tensor core thật — và không run nào còn có thể gắn nhãn
fp32 mà chạy bf16.

### 14.6 Kaggle: `machineShape` và số GPU — **đã đo, đúng 2 GPU**

Kernel `vutuong123/sow-math-gpu-check` (log ở [`runs/kaggle-gpu-check.txt`](runs/kaggle-gpu-check.txt)) trả lời dứt điểm:

```
torch 2.11.0+cu128 | cuda 12.8 | is_available True
device_count = 2
gpu 0: Tesla T4 sm_75 15.6 GB | SMs=40
gpu 1: Tesla T4 sm_75 15.6 GB | SMs=40
CUDA_VISIBLE_DEVICES = None
torch.cuda.is_bf16_supported()      = True      <- bf16 MO PHONG, dung nhu da ghi o §14.1-14.2
trainer bf16_native() (major >= 8)  = False     <- nen policy moi ep ve fp32, dung thiet ke
```

⇒ **Một session Kaggle = 2× T4 16 GB cùng lúc**, cả hai `sm_75`, không tensor core bf16. `machine_shape`
`NvidiaTeslaT4` trong tài liệu `kaggle-cli` nghĩa đúng là *"GPU T4 ×2"*. Trainer hiện **chỉ dùng GPU 0**
(không có DDP) nên **GPU thứ hai nằm không** — xem §16 cho kế hoạch dùng cả hai.

---

## 16. 2× T4: tính toán chạy tối ưu

### 16.1 Kinh tế học trước, kỹ thuật sau

Kaggle tính quota theo **giờ wall-clock**, không theo số GPU: staff trả lời trong thread "New GPU (T4s)
options" rằng **1 h T4×2 = 1 h quota**. Nghĩa là **GPU thứ hai miễn phí về quota** — dùng nó chỉ có lãi.
(Hạn mức 30 h/tuần, mỗi phiên tối đa 12 h; cả hai đều áp theo wall-clock.)

### 16.2 Vì sao data-parallel là đủ rẻ ở đây

Model chỉ **191.084.544 param**, nên allreduce mỗi bước là `191.084.544 × 4 B =` **764,3 MB** — và đó là
**chi phí cố định**, không phụ thuộc batch. Với ring 2 rank, mỗi rank gửi+nhận 382 MB:

| PCIe hiệu dụng | allreduce | % của bước | bước | **kt/s** | 1 epoch |
|---|---|---|---|---|---|
| 12 GB/s | 63,7 ms | 2,6 % | 2.523 ms | **3,25** | 12,45 h |
| 8 GB/s | 95,5 ms | 3,9 % | 2.555 ms | **3,21** | 12,60 h |
| 6 GB/s | 127,4 ms | 5,2 % | 2.587 ms | **3,17** | 12,76 h |

Bước cơ sở là số **đo thật** (fp32, per-GPU `micro_bsz=8` → 2459,3 ms cho 4096 token, 11,87 GB — vừa
15,6 GB của mỗi T4), batch toàn cục thành **8192 token/bước**. Chưa trừ overhead NCCL khởi tạo.

### 16.3 Kết luận kế hoạch

| | 1 GPU (`sow-math-fp32-opt` đang xếp hàng) | **2 GPU (DDP)** |
|---|---|---|
| kt/s | 1,67 (đo) | **3,17–3,25** (ước) |
| 1 epoch | 24,2 h = **3 phiên** | **12,5 h = 2 phiên** |
| quota tiêu | ~24,2 h | **~12,6 h** |
| GPU 1 | nằm không | dùng hết |

Tham số cho bản 2 GPU: `dtype=fp32` (T4 bị ép) · **per-GPU `micro_bsz=8`** (batch toàn cục 8192) ·
`grad_cp=False` · `warmup_steps=200` (= 1,64 M token / 8192) · lr và `exit_tokens` giữ nguyên.

**Điều còn thiếu là code:** trainer chưa có DDP. Cần: spawn 2 tiến trình + `init_process_group("nccl")`
(kernel build xong ở tiến trình cha **trước** khi spawn để hai tiến trình con chỉ *load* cache, tránh
đua ninja), sampler seed theo `(seed, step, rank)`, `clip_grad_norm_` và cờ `skip_nonfinite` phải allreduce
để hai rank hành xử giống nhau, checkpoint/wandb chỉ ở rank 0, nhánh `world_size=1` phải trùng khít hành
vi hiện tại. Trước khi chạy full epoch nên đo thật bằng một kernel bench 20–50 bước: xác nhận kt/s ~3,2
và khẳng định hai rank giữ tham số giống nhau.

**Tham chiếu đối chứng:** nếu *cho phép* bf16 mô phỏng + fused trên T4 thì 2 GPU sẽ là **5,30 kt/s / 7,6 h
= 1 phiên** — nhưng mode đó đã bị policy từ chối (§14.5).

### 16.4 Đã implement: `nproc=2` (2026-10-21)

CFG có thêm **`nproc`** (mặc định **1** = đúng hành vi cũ, từng byte). `nproc=2` chạy **data parallel**
qua 2 GPU. Đường 1 GPU **không đổi** (đã kiểm: smoke bsz 4 cho đúng `first loss 11.2436` như trước khi
sửa — tức khoá sampler được giữ nguyên, xem dưới).

Những quyết định đáng ghi lại:

| | |
|---|---|
| **Không dùng `nn.parallel.DistributedDataParallel`** | Hook giảm gradient của DDP chỉ chạy trong `DistributedDataParallel.forward()`, tức chỉ khi gọi `model(x)`. Model này được lái bằng `model.forward_features(x)` + `compute_loss(model, ...)` ⇒ hook **không bao giờ chạy**, gradient ở lại từng rank, hai replica trôi khỏi nhau **mà đường loss vẫn trông khoẻ**. Nên giảm gradient là **tường minh**: `all_reduce_grads()` sau `backward()`, chia cho `world` (trung bình gradient, **không** trung bình weight — với master AdamW thì trung bình weight là thuật toán khác và sai) |
| **Khởi động** | `launch_ddp()` cho cha chạy lại chính file này bằng `python <file>` cho từng rank, truyền `SOW_CFG` (config đã resolve) + `SOW_RANK`/`SOW_WORLD`. Dùng subprocess chứ không `multiprocessing.spawn` vì script kernel của Kaggle chạy trong notebook, `spawn` cần re-import `__main__` — không đáng tin. **Kernel build ở tiến trình cha TRƯỚC khi spawn** để hai con chỉ load cache (không đua ninja trên cùng thư mục) |
| **Seed** | **Mọi rank seed y hệt nhau.** Data parallel cần các replica **giống hệt**; rank đi vào **dữ liệu** (`Sampler.get_batch` thêm rank vào khoá), không đi vào khởi tạo |
| **Đồng bộ quyết định** | Cờ `skip_nonfinite` và việc `break` khi OOM trong bench đều qua `all_ranks_true()` (allreduce MAX). Một rank bỏ bước/ngắt vòng lặp trong khi rank kia đi tiếp thì **treo cả nhóm**, hoặc tệ hơn là hai model khác nhau |
| **Clip** | **Không** cần collective thứ hai: sau `all_reduce_grads` mọi rank giữ gradient **giống hệt**, nên norm cục bộ **chính là** norm toàn cục |
| **Chỉ rank 0** | in tiến độ, ghi `train_log.csv`, checkpoint, wandb, weights cuối |
| **`param_checksum()`** | in tổng toàn bộ weight của **từng rank** khi `world>1`. Đây là phép kiểm "hai rank có phải một model không" |

**Và nó bắt được một bug thật.** Bản đầu tôi seed `seed + rank`; smoke 20 bước trên T4 trả về:

```
[r1] [ddp] param checksum after 20 steps: 29704.240993
[r0] [ddp] param checksum after 20 steps: 29888.306422     <- lệch 0,6 %, không phải nhiễu làm tròn
```

Hai replica **khởi tạo khác nhau**, nên mọi allreduce sau đó chỉ đang trung bình hai model khác nhau. Sửa
thành seed giống hệt trên mọi rank (rank chỉ vào dữ liệu). Loss của hai rank **cũng lệch** (6,851 so với
6,903) — nhưng đó là hệ quả bình thường của việc mỗi rank đọc một batch khác; cái *không* bình thường là
weight lệch, và chỉ checksum nói ra điều đó.

**Trạng thái kiểm chứng:** `test_sow_math_fp32.py` **44/44 PASS**; smoke 1 GPU cho đúng `first loss
11.2436` như trước; `nproc=2` trên máy 1 GPU thoát với thông báo rõ (`nproc=2 but only 1 GPU(s)
visible`). Trên Kaggle: `manhngtuan27/sow-math-ddp-smoke` (account 4, smoke 20 bước) và
`vutuong123/sow-math-smoke-2gpu` (account 3) đang chờ trong hàng đợi — **checksum phải khớp** mới coi là
xong; `vudieulinh001/sow-math-bench-2gpu` (account 2, `bench_bsz 8,10` per GPU, corpus thật) sẽ cho kt/s
thật của cấu hình 2 GPU.

**Cảnh báo vận hành:** cha **không** forward signal cho các con. Thoát ra vì hết `time_budget_min` thì hai
rank tự quyết định ở **cùng một vòng lặp** (bước đi song song, cùng đồng hồ) nên đối xứng; còn SIGTERM chỉ
đến một tiến trình thì rank kia có thể treo tới khi hết timeout 45 phút — vì vậy `time_budget_min=690`
phải luôn nhỏ hơn trần phiên 12 h của Kaggle, đúng như nó đang là.

### 17. 2026-10-21 — DDP đã được kiểm chứng, và run 2 GPU thật (`sow-math-fp32-2gpu`)

#### 17.1 Kiểm chứng DDP: hai rank là **một** model

Smoke 2 GPU trên account 6 (`thongminhyeunu/sow-math-ddp-smoke`, 2×T4, synthetic), sau khi sửa seed:

```
[ddp] rank 0 -> cuda:0 (Tesla T4)
[ddp] rank 1 -> cuda:1 (Tesla T4)
[r0]/[r1] [ddp] process group up (nccl, 2 ranks)
[r0] [done] steps=20 tokens=81,920 avg=3.81kt/s
[r1] [ddp] param checksum after 20 steps: 29683.482235
[r0] [ddp] param checksum after 20 steps: 29683.482235     <- khớp tới 6 chữ số: cùng một model
```

⇒ launch 2 tiến trình (subprocess, không `spawn`), NCCL, allreduce gradient, chia batch theo rank, và
checksum đều chạy đúng **trên phần cứng thật**. 3,81 kt/s ở per-GPU `bsz 4`; ở `bsz 8` phải cao hơn.

#### 17.2 Corpus cho account **không tạo được dataset** (và cách đã chọn)

| account | tạo dataset | ghi chú |
|---|---|---|
| 1 `tritueviet` | ✅ (dataset gốc) | **hết quota GPU tuần** |
| 2 `vudieulinh001` | ✅ (bản riêng) | slot GPU đang bận |
| 3 `vutuong123`, 4 `manhngtuan27`, 6 `thongminhyeunu` | ❌ **403** | cần phone verification; account 4 đã **được xoá sạch** theo yêu cầu |

Kaggle không cho account khác gắn dataset private, và `kagglesdk` **không có API tạo Secrets**. Nên chỉ còn
hai đường: **(A)** công khai một bản dataset của corpus, hoặc **(C)** đưa **HF token** vào kernel private.
Đã chọn **(C)** vì không publish dữ liệu:

- CFG có thêm **`hf_token`**; `hf_fetch()` set `HF_TOKEN` từ nó rồi `hf_hub_download` (thêm cả pip-install
  `huggingface_hub` nếu image thiếu).
- **`_SECRET_KEYS = ("wandb_key", "hf_token")`** và mọi chỗ in/lưu cfg đi qua `_cfg_public()`: **không** ra
  log GPU, **không** vào wandb config, **không** vào checkpoint. `push_kernel.py` cũng redact khi echo CFG.
  (Trước bản này `wandb_key` **đang** bị ghi vào checkpoint — nay cả hai đều kín.)
- Đã kiểm: chạy với `--hf_token SECRET_SHOULD_NOT_APPEAR` ⇒ token xuất hiện **0 lần** trong output.
- Token **không** nằm trong git: nó chỉ vào file tạm mà `push_kernel.py` xoá sau khi push.

#### 17.3 Run đang chạy

| | |
|---|---|
| Kernel | <https://www.kaggle.com/code/thongminhyeunu/sow-math-fp32-2gpu> |
| Account | 6 (`thongminhyeunu`) — **queue trống nên chạy ngay** |
| Trạng thái | **complete** — 1 epoch trọn trong 1 phiên, kết quả ở §17.4 |

```
nproc=2              <- DATA PARALLEL qua 2 T4 của cùng session (da validate o 17.1)
dtype=fp32           <- policy moi: T4 sm_75 khong co tensor core bf16 => ep ve fp32
micro_bsz=8          <- PER GPU (da do: 11,87 GB, vua 15,6 GB); batch toan cuc = 8192 token/buoc
grad_cp=False · use_fused=False · head_bf16=False        <- nhu BENCH.md
warmup_steps=200     <- 1,64 M token / 8192 = giu dung warmup theo token
lr 6e-4 -> 6e-5 · exit_tokens=145479034 · time_budget_min=690 · ckpt_every_min=20 · resume=none
```

Kỳ vọng (từ §16 + số đo): **3,17–3,25 kt/s** ⇒ 1 epoch 145,48 M token ≈ **12,5 h = 2 phiên** (phiên 2
ngắn ~1 h), và quota tính theo wall-clock nên **2 GPU không tốn thêm gì** so với chạy 1 GPU (24,2 h).

**Lấy kết quả khi `complete`:**

```bash
python3 scripts/kg.py --account 6 status thongminhyeunu/sow-math-fp32-2gpu
python3 scripts/kg.py --account 6 output thongminhyeunu/sow-math-fp32-2gpu -o kernel_out_fp32_2gpu
python3 sow_math_eval.py --weights kernel_out_fp32_2gpu/sow-math-fp32-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
```

Nối phiên 2 (khi phiên 1 chạm `time_budget_min`): push lại y nguyên kernel với
`--kernel-source thongminhyeunu/sow-math-fp32-2gpu` và `resume=""` để nối từ `ckpt_latest.pt`.

#### 17.4 KẾT QUẢ — 1 epoch trong **một** phiên, và chấm được **118/500 = 23,60 %**

Run xong với `[exit] reached exit_tokens` (**không** phải time budget) ⇒ **1 epoch trọn trong 1 phiên**,
không cần phiên 2. Không có bước non-finite nào.

| | dự tính (§16.2) | **đo thật** |
|---|---|---|
| kt/s | 3,17–3,25 | **4,34** |
| 1 epoch | 12,5 h = 2 phiên | **9,32 h = 1 phiên** |
| VRAM / GPU | 8,29 GB (planner, **sai** — xem dưới) | **11,87 GB** |
| quota | 12,6 h | **9,32 h** (còn 20,7 h/tuần của account 6) |

```
[r0] [done] steps=17759 tokens=145,481,728 elapsed=559.5min avg=4.34kt/s
[r1] [done] steps=17759 tokens=145,481,728 elapsed=559.4min avg=4.34kt/s
[r1] [ddp] param checksum after 17759 steps: -254631.079508
[r0] [ddp] param checksum after 17759 steps: -254631.079508     <- van la MOT model sau 17.759 buoc
[exit] reached exit_tokens=145,479,034
[final] weights -> /kaggle/working/sow-math-fp32-final.pth
[ternary:final] blocks.0.att.key: -1=33.87% 0=32.26% +1=33.87%
[ternary:final] blocks.0.ffn.key: -1=33.20% 0=33.28% +1=33.52%
[ternary:final] blocks.11.att.value: -1=33.90% 0=32.09% +1=34.01%
```

Loss 11,2465 → **0,8859**; kt/s phẳng 4,32–4,39 suốt run ⇒ **2,6× throughput của 1 GPU** (1,67 → 4,34,
không chỉ 2×, vì batch toàn cục 8192 dùng GPU tốt hơn).

**Chấm điểm** (`runs/kaggle-fp32-2gpu-eval-bitnet.txt`):

| | |
|---|---|
| `--bitnet` (500 câu) | **118/500 = 23,60 %** |
| trong ±999 | **118/118 = 100,00 %** |
| ngoài ±999 | 0/382 = 0,00 % |
| `--fp32-eval` | 0/500 — bỏ ternary thì master thô không phải model (QAT), không phải dấu hiệu hỏng |

**Đây là kết quả dứt điểm của cả nhánh:** 23,60 % / 100 % in-range **trùng khớp** tham chiếu dense
`2.0/sow-math` (118/500, 118/118) và tham chiếu ternary fp32 `sow-ternary-math8m` (loss 0,885) — trong khi
**cả 3 epoch fp16 đều 0/500**. Ngoài ±999 vẫn 0/382 ⇒ **học thuộc bảng, không học thuật toán cộng**, đúng
kết luận của 2.0; ba hướng tiếp theo đều là bài toán **data**, không phải model.

**Bug planner mà run này lộ ra:** planner dự **8,29 GB/GPU** trong khi card dùng **11,87 GB**, vì
`predict_peak_gb()` dùng hằng số activation của dtype 16-bit vô điều kiện (alpha 8,954e-8) kể cả khi
`dtype=fp32` (đúng phải là 1,79e-7 — vốn đã ghi trong comment của chính nó). Đã sửa: chọn alpha theo
`_cfg_dt(cfg)`. Giờ planner dự **11,67** cho fp32 bsz 8 (đo 11,87) và vẫn **9,18** cho bf16 bsz 12
(đo 9,14).

---

## 15. 2026-10-21 — run T4 theo policy mới + tham số tối ưu (`sow-math-fp32-opt`)

Phiên §13.3 chạy sai dtype (`auto` → bf16) và sai cấu hình tốc độ; §14.5 đã bỏ `auto` và ép T4 về fp32.
Run này là bản **chạy thật, đúng policy, đúng tham số đo được là nhanh nhất trên T4**.

| | |
|---|---|
| Kernel | <https://www.kaggle.com/code/vudieulinh001/sow-math-fp32-opt> |
| Account | **2 (`vudieulinh001`)** — account 1 (`tritueviet`) đã **hết quota GPU tuần (30 h)** |
| Dataset | `vudieulinh001/sow-math-add8m-data` (bản riêng của account 2; dataset account 1 là private nên account khác không gắn được) |
| Trạng thái | **đã push, đang xếp hàng** (log Kaggle chỉ đọc được khi `complete`) |
| GPU | dùng **1 trong 2** T4 của session — xem §16 cho kế hoạch DDP (ước **3,2 kt/s, 12,6 h = 2 phiên**) |

Cấu hình đã bake (mỗi lựa chọn đều có số đo đứng sau — xem [`BENCH.md`](BENCH.md)):

```
dtype=fp32          <- policy mới: T4 sm_75 không có tensor core bf16 => bf16 bị ÉP về fp32
use_fused=False     <- 8 kernel fused là bf16-only, tự tắt khi dtype=fp32
head_bf16=False     <- như trên
grad_cp=False       <- đo: grad_cp là chi phí thuần, tốn 19-23 % kt/s khi VRAM còn chỗ
micro_bsz=8         <- fp32 bsz 8 là điểm LỚN NHẤT còn vừa 16 GB (bsz 12 OOM); 1.67 kt/s, 11,87 GB
warmup_steps=400    <- 267 x 6144 / (8 x 512): giữ đúng 1,64 M token warmup khi batch đổi
lr_init=6e-4 · lr_final=6e-5            <- lịch của sow-ternary-math8m, giữ nguyên để còn so được
exit_tokens=145479034 (1 epoch, TỔNG) · time_budget_min=690 · ckpt_every_min=20 · resume=none
machine-shape=NvidiaTeslaT4 · 4096 token/step
```

**Kỳ vọng (từ số đo bench, không phải suy diễn):** 1,67 kt/s ⇒ ~2.450 ms/bước ⇒ **~69 M token/phiên**
(11,5 h) ⇒ 1 epoch 145,48 M token ≈ **24,2 h = 3 phiên**. So với run §13.3 (1,61 kt/s, và bị ghim ở 5,2 GB
VRAM vì tin rằng mình đang fp32) run này **nhanh hơn ~4 %** và, quan trọng hơn, **đúng dtype**.

**Cái giá đã ghi ở §14.5:** đường bf16 mô phỏng + fused trên T4 đo được 2,54–2,65 kt/s, tức nếu chỉ tối ưu
wall-clock thì run này chậm hơn ~59 %. Đường đó không còn được chọn vì `bf16` từ nay nghĩa là tensor core
thật. Muốn quay lại thì sửa `bf16_native()`, không phải sửa preset.

**Lấy kết quả (chỉ đọc được khi `complete`):**

```bash
cd 2.1/sow-math
python3 scripts/kg.py --account 2 status vudieulinh001/sow-math-fp32-opt
python3 scripts/kg.py --account 2 output vudieulinh001/sow-math-fp32-opt -o kernel_out_fp32_opt
#   -> train_log.csv, ckpt_latest.pt, sow-math-fp32-final.pth, kernel.log
python3 sow_math_eval.py --weights kernel_out_fp32_opt/sow-math-fp32-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
```

**Nếu phiên 1 chạm `time_budget_min` mà chưa hết epoch** (chắc chắn xảy ra: cần 3 phiên), push lại y
nguyên kernel với output phiên trước làm data source và `resume=""` để nối từ `ckpt_latest.pt`:

```bash
python3 scripts/kg.py --account 2 push vudieulinh001/sow-math-fp32-opt \
    <bản .py đã bake CFG> --dataset vudieulinh001/sow-math-add8m-data \
    --kernel-source vudieulinh001/sow-math-fp32-opt --machine-shape NvidiaTeslaT4
# (override resume="" để find_resume_ckpt quét /kaggle/input/**/ckpt_latest.pt)
```

> Chưa có kết quả ở thời điểm viết: kernel đang **queued** (Kaggle không cho đọc log giữa phiên, và hàng
> đợi GPU hôm nay dài — kernel `sow-math-gpu-check` của §14.6 cũng còn queued sau ~40 phút). Số thật của
> phiên 1 sẽ được ghi vào §15.1 khi run xong, kèm `train_log.csv` trong `runs/`.

---

## 18. 2026-10-22 — sửa **luồng train** rồi chạy lại 1 epoch (`sow-math-fp32-2gpu-epoch`)

Review toàn bộ luồng train (không chỉ model/kernel) tìm ra 8 lỗi. Bốn lỗi trong số đó **đổi chính dữ
kiện của run §17.4** — nên run này là bản chạy lại với code đã sửa, **cùng card, cùng batch, cùng lr**,
để so trực tiếp được.

| | trước | sau |
|---|---|---|
| `sampler` | random **có hoàn lại**; mô phỏng đo thật: **63,14 %** cửa sổ không bao giờ được thấy | `"epoch"`: mỗi cửa sổ aligned đúng **1 lần** / pass (`default_rng([seed, pass]).permutation`) |
| `warmup` | `warmup_steps` — đổi batch là đổi luôn độ dài warmup tính bằng token | `warmup_tokens=1640448`, ghim theo token |
| val loss | **không có** — run 0/500 vẫn in ra loss curve đẹp (§8) | `eval_holdout=1024` windows bị **loại khỏi stream train**, `eval_every_steps=500` in `val_loss` |
| resume | chỉ đọc `ckpt_latest.pt`, chết nếu nó bị torn write | fallback `ckpt_prev.pt` + guard so cfg của checkpoint (`FATAL` / `NOTE`) |
| skip step | `tokens_seen += tokens_per_step` cả khi step bị bỏ | step bị bỏ **không** bị tính vào ngân sách token, batch không thủng lỗ |
| data | `[cands[0]]` sau sort theo size — corpus nhiều shard thì **chỉ train 1 shard** mà vẫn tự gọi là 1 epoch | mọi `.bin`, dedupe theo realpath, in bảng `N corpus file(s)` |
| DDP | `_GRAD_LIST` build một lần; SIGTERM không forward cho các rank | build lại theo model + `all_gather` số grad (mismatch là exit); forward SIGTERM/SIGINT |
| secret/ckpt | `torch.load(weights_only=False)` trên ckpt auto-glob từ `/kaggle/input`; file tạm chứa `hf_token` nằm lại khi push lỗi | `weights_only=True` (không pickle từ dataset gắn vào); `try/finally` xoá file tạm |

**Kiểm chứng trước khi push:** `test_sow_math_fp32.py` **64/64 PASS**, và run THẬT end-to-end trên corpus
ADD_base_8M (`n_layer 4 · ctx_len 256 · fp32/eager`, 3 phút/luồng):

```
[data] epoch sampler: 568,276 windows x 256 tok = 145,478,656 token = ONE pass
[eval] step 21  val_loss 4.2626 train_loss 7.7404      <- val loss THẬT đầu tiên của cả nhánh
[eval] step 181 val_loss 1.3511 train_loss 1.3413
[exit] reached exit_tokens=200,000 -> [ckpt] saved -> [final] weights
[resume] loading ./out_flow/ckpt_latest.pt
[resume] NOTE: exit_tokens changed since the checkpoint: 200000 -> 400000   (WARN: batch shape)
[resume] FATAL: this checkpoint was made by a DIFFERENT model/data-order config:
               ctx_len: checkpoint=256 this run=128                         (FATAL: model shape)
[resume] no ckpt_latest.pt -- falling back to ./out_flow/ckpt_prev.pt (a torn checkpoint write)
[signal] SIGTERM/SIGINT -> will checkpoint and exit  /  [ckpt] saved step=191  /  exit code 0
```

**Run đã push** — account 6, vẫn là account có queue trống và còn quota tuần (§17.2: account này không
tạo được dataset nên corpus đi đường `hf_token`):

| | |
|---|---|
| Kernel | <https://www.kaggle.com/code/thongminhyeunu/sow-math-fp32-2gpu-epoch> |
| Corpus | `tritueviet/sow-math` qua `hf_hub_download` — đã kiểm: `HEAD` **có** token = 200, **không** token = 401 |
| Trạng thái | **complete** — 1 epoch trọn trong **1** phiên; kết quả + chấm điểm ở §18.1 |
| Đối chứng | §17.4 `sow-math-fp32-2gpu` — 4,34 kt/s · 9,32 h · loss 0,8859 · **118/500 = 23,60 %** |

```
nproc=2 micro_bsz=8 (per GPU) -> batch toan cuc 8.192 token/buoc      (giong het §17.3)
dtype=fp32 use_fused=False head_bf16=False grad_cp=False             (policy T4 + BENCH.md §5)
sampler=epoch eval_holdout=1024 eval_windows=64 eval_every_steps=500      <- MOI
warmup_steps=0 warmup_tokens=1640448                                       <- MOI (ghim theo token)
lr_init=6e-4 lr_final=6e-5
exit_tokens=144949248 time_budget_min=690 ckpt_every_min=20 resume=none seed=42
```

`exit_tokens` **không còn** là 145.479.034: `eval_holdout=1024` rút 1.024/284.137 cửa sổ khỏi stream train
(0,36 %), nên một pass trọn vẹn = `283.113 x 512 = 144.953.856` token và bước cuối vừa khít ở
**17.694 bước x 8.192 = 144.949.248** (dư 9 cửa sổ = 0,005 %). Cosine vì thế kết đúng tại `lr_final` khi
epoch kết thúc, thay vì tràn sang pass 2.

**Kỳ vọng:** kt/s ~4,34 như §17.4 (đổi thứ tự đọc file không đổi toán học) ⇒ 17.694 bước ≈ **9,3 h = 1
phiên**; 36 lần eval, mỗi lần ~15 s (chỉ rank 0 tính val loss) ≈ 9 phút = 1,6 % thời gian run. Hai số cần
đọc khi `complete`:

1. cột `val_loss` — lần đầu nhánh này có một con số đo trên dữ liệu **chưa từng train**; 0/500 mà
   `val_loss` vẫn giảm là dấu hiệu memorise, không phải dấu hiệu học.
2. loss cuối so với 0,8859 của §17.4 — nếu data order (63 % coverage) là nguyên nhân "học thuộc bảng" thì
   100 % coverage phải đổi kết quả; nếu không đổi, kết luận §17.4 ("đây là bài toán **data**, không phải
   model") đứng nguyên và có số đo mới.

**Lấy kết quả:**

```bash
cd 2.1/sow-math
python3 scripts/kg.py --account 6 status  thongminhyeunu/sow-math-fp32-2gpu-epoch
python3 scripts/kg.py --account 6 output  thongminhyeunu/sow-math-fp32-2gpu-epoch -o kernel_out_epoch
python3 sow_math_eval.py --weights kernel_out_epoch/sow-math-fp32-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
```

**Sự cố khi push, ghi lại vì nó sẽ lặp lại:** `HF_TOKEN_VAL="$HF_TOKEN" python3 ... hf_token="$HF_TOKEN_VAL"`
**im lặng ra `hf_token=''`** — bash expand `$HF_TOKEN_VAL` *trước* khi prefix assignment có hiệu lực. Kernel
đầu tiên của §18 vì thế được push mà không có token (sẽ chết ngay ở bước fetch data với 401). Phải viết
`hf_token="$HF_TOKEN"` thẳng vào lệnh, và kiểm file đã bake bằng **độ dài chuỗi**, không in nội dung ra log.

---

#### 18.1 KẾT QUẢ — 117/500 = 23,40 %, in-range 117/118; kết luận §17.4 **đứng nguyên**

Run xong với `[exit] reached exit_tokens` (**không** phải time budget) ⇒ **1 epoch trọn trong 1 phiên**,
không cần phiên 2. Không có bước non-finite nào.

| | dự tính | **đo thật** |
|---|---|---|
| kt/s | ~4,34 (như §17.4) | **4,52** |
| bước / token | 17.694 | **17.694 bước · 144.949.248 token = 1,0000 pass** |
| thời gian | ~9,3 h = 1 phiên | **538,8 min (~9,0 h) = 1 phiên** |
| VRAM / GPU | 11,87 GB | **11,87 GB** |
| skip | 0 | **0** |

```
[r0] [done] steps=17694 trained_tokens=144,949,248 (1.0000 pass) skipped=0 elapsed=538.9min avg=4.52kt/s | final val_loss=0.8871
[r1] [done] steps=17694 trained_tokens=144,949,248 (1.0000 pass) skipped=0 elapsed=538.8min avg=4.52kt/s
[r1] [ddp] param checksum after 17694 steps: -363902.943117
[r0] [ddp] param checksum after 17694 steps: -363902.943117     <- van la MOT model sau 17.694 buoc
[exit] reached exit_tokens=144,949,248
[eval] FINAL val_loss 0.8871 at 144.95M trained token (1.0000 pass) | train_loss 0.8856 exp(loss)=2.43
[ternary:final] blocks.0.att.key: -1=33.55% 0=32.95% +1=33.50%
```

Loss 11,2465 → **0,8856**; kt/s 4,52 ⇒ nhanh hơn ~4 % so với 4,34 của §17.4 (đổi thứ tự đọc file không
đổi toán học, đúng như kỳ vọng). 8 lỗi luồng train đã sửa ở đầu §18 **không** làm run sập: `resume`,
`skip`, `data` nhiều shard, DDP grad-list đều im lặng đúng như thiết kế.

**Hai số đã hứa ở §18 đã đọc được:**

1. `val_loss` **có thật** — 861 điểm suốt pass, 4,26 → **0,8871**, giảm đơn điệu. Đây là lần đầu nhánh này
   có một con số đo trên dữ liệu **chưa từng train**; nó giảm là bằng chứng model đang học trên phân bố
   held-out, không chỉ in loss train.
2. loss cuối **0,8856** so với **0,8859** của §17.4 — chênh 0,0003, tức **không đổi**.

**Chấm điểm** (`runs/epoch-eval-bitnet.txt` / `runs/epoch-eval-bitnet.json`, `--bitnet`, 500 câu, trên RTX
3060 — 218 s cho 500 câu, 7,8 tok/s):

| | §18 (epoch sampler · 100 % coverage) | §17.4 (random có hoàn lại · 63 % coverage) |
|---|---|---|
| `--bitnet` (500 câu) | **117/500 = 23,40 %** | 118/500 = 23,60 % |
| trong ±999 | **117/118 = 99,15 %** | 118/118 = 100,00 % |
| ngoài ±999 | 0/382 = 0,00 % | 0/382 = 0,00 % |

Lệch **đúng 1 câu**, và câu đó nằm **trong** dải train: `-75 + -104 = ?` → dự `-189` (ref `-179`) — một cú
trượt dấu/mượn. Ngoài ±999 vẫn **0/382** ⇒ vẫn học thuộc bảng, không học thuật toán cộng.

**Đây là câu trả lời cho câu hỏi đặt ở §18:** đổi data order (63 % → 100 % coverage) **không** dịch
chuyển kết quả (117 vs 118, loss 0,8856 vs 0,8859). Vậy nguyên nhân "học thuộc bảng" **không** phải độ
phủ của sampler ⇒ kết luận §17.4 ("đây là bài toán **data**, không phải model") **đứng nguyên**, và giờ
có thêm một số đo độc lập (100 % coverage) đỡ lưng. Ba hướng tiếp theo vẫn nên là bài toán **data**.

## 19. 2026-10-24 — shard optimizer state (`zero_opt`) + lưới `grad_cp × bsz` (`bench_grad_cp`)

Hai việc, đều là **cờ mặc định tắt/không đổi hành vi cũ**:

1. **`zero_opt` (ZeRO-1)** — shard **8 B state của AdamW** qua các rank khi `nproc>1`. Chỉ state, không
   shard master/fp32 weight, nên static `12 → 4 + 8/nproc B/param`: V221 `1,09 → 0,73 GB/GPU`, V65536
   `2,29 → 1,53 GB/GPU`. Toán **y hệt** (mỗi param do đúng một rank cập nhật bằng cùng gradient đã
   all-reduce, qua **cùng `torch.optim.AdamW`**), rồi broadcast giá trị về mọi rank. Đường `world=1` và
   `zero_opt=0` **không đổi một byte**. Checkpoint vẫn là **format full** (`gathered_state_dict()` là
   collective, chỉ rank 0 nhận kết quả rồi ghi) nên resume được ở **mọi `nproc`**, `zero_opt` chỉ là key
   **WARN** khi resume.
2. **`bench_grad_cp`** + lưới `micro_bsz × grad_cp` trong `--plan` — bảng "(c)" để chốt `micro_bsz` cho
   run epoch bằng **số đo thật** trên card, không phải suy luận.

**Bằng chứng local (RTX 3060, V221, corpus thật):** `test_sow_math_fp32.py` **101/101 PASS**, trong đó §11
kiểm losslessness **bit-for-bit** (một bước shard 2 mảnh == một bước AdamW thường, `max|d|=0.0e+00`),
`state_dict()` gather khớp format AdamW thường, và `load_state_dict` hai chiều. Smoke 4 bước:
`zero_opt=0` và `zero_opt=1` (nproc=1) cho **cùng** `first_loss 5,4609` / `last_ema 5,020` — tức cờ này là
no-op khi không có gì để shard.

**ĐÃ ĐO trên 2×T4 thật (2026-10-24, account 2 `vudieulinh001`, `sow-math-v221-bench-2gpu`) — bảng đầy đủ
ở [`BENCH.md §2c`](BENCH.md).** Một run đo cả hai trục (`bench_bsz=10,12,14,16 bench_grad_cp=0,1
bench_zero_opt=0,1`), corpus qua `hf_token` nên **V221 tới được runner** (`[vocab] map compact 65536 -> 221`):

```bash
python3 scripts/push_kernel.py --account 2 --slug sow-math-v221-bench-2gpu \
    --machine-shape NvidiaTeslaT4 smoke=False nproc=2 dtype=fp32 micro_bsz=8 \
    grad_cp=False use_fused=False head_bf16=False \
    bench_bsz=10,12,14,16 bench_grad_cp=0,1 bench_zero_opt=0,1 bench_fused=0 bench_head_bf16=0 \
    resume=none hf_token=$HF_TOKEN          # no --dataset: hf_fetch pulls the .bin AND the vocab map
```

Kết quả gọn:

| | |
|---|---|
| **(a) `zero_opt` đúng trên 2 GPU** | `param_checksum` hai rank **khớp 6 chữ số** (`30301.715862`); peak VRAM **−0,36 GB ở mọi điểm** |
| **(a) có đáng không** | **Không, ở V221.** Không mở thêm `bsz` nào (16 vẫn OOM) và khi `grad_cp=False` mất **~10–11 % kt/s** ⇒ giữ `zero_opt=False` |
| **(c) chốt cấu hình** | fp32 · `nproc=2` · `grad_cp=False` · **`micro_bsz=12`** · **12,02 GB** (bsz 4–14 đều vừa, `bsz 16` OOM) |
| **`grad_cp`** | trong cùng session chậm hơn **25–33 %**, và tăng tới `bsz 32` cũng **không** lấy lại kt/s ⇒ không đáng |
| **kt/s — không dùng được để chốt `bsz`** | cùng config lệch **9,6–17,3 %** giữa các session (`BENCH.md §2c`), lớn hơn chênh giữa các `bsz` trong dải 4–14 (**4–8 %**). VRAM thì **tái lập tuyệt đối**. ⇒ chọn `bsz` theo VRAM + ý nghĩa batch, không theo kt/s |

**V65536 cũng đã đo** (`sow-math-v65536-bench-2gpu`, cùng kernel, `--dataset vudieulinh001/sow-math-add8m-data`,
không `hf_token` ⇒ `[vocab] no map -> 65536`, 191.084.544 param) — bảng đầy đủ `BENCH.md §2d`:

| | |
|---|---|
| `zero_opt` | **−0,76 GB ở mọi điểm** (khớp `4·P/2`); khi `grad_cp=True` giá chỉ **~1,5 % kt/s** |
| **quyết định** | `zero_opt` đưa `bsz 12` từ **OOM → 14,29 GB** (planner dự 14,28); `bsz 13` vẫn OOM |
| nhưng | `bsz 12` (3,92 kt/s) **chậm hơn** `bsz 8–10` (4,26–4,49) ⇒ `zero_opt` ở V65536 là để *mở global batch*, không phải để nhanh hơn |
| toàn cảnh | V65536 ≈ 3,5–4,5 kt/s vs V221 ≈ 7–8 kt/s ⇒ compaction gần **gấp đôi** throughput |
| lưu ý | ô `grad_cp=0·zero_opt=0·bsz 8` là **outlier** (lệch với §17.4 cùng cấu hình: 2,58 vs 4,34 kt/s) ⇒ summary in "+65 %" là giả |

## 20. 2026-10-24 ~23:51 — epoch **V221 trên code có bốn knob mới** (`sow-math-v221-epoch1`, account 7)

Run đầu tiên mang commit `3d3aa92` (bucket all-reduce, `accum_steps`, `tf32`, preload + bỏ vòng
`isfinite`) chạy **corpus thật** trên 2×T4. Cấu hình lấy **đúng §5 BENCH** — tức `accum_steps=1` và
`tf32=False`, hai cái đó vẫn là *ứng viên chưa chốt* (chưa đo trên sm_75, và tf32 không bit-for-bit với
nhánh fp32 tham chiếu). Bốn thứ có hiệu lực thật trong run này đều là mặc định **an toàn về số học**:
bucket 32 MB (399 → 12 collective, **bit-for-bit** với vòng per-param), guard bằng `total_norm` của
`clip_grad_norm_`, preload corpus (cap 2 GiB), `skip_nonfinite` giữ nguyên ngữ nghĩa.

```bash
cd 2.1/sow-math
python3 scripts/push_kernel.py --account 7 --slug sow-math-v221-epoch1 \
    --machine-shape NvidiaTeslaT4 \
    smoke=False nproc=2 micro_bsz=6 grad_cp=False zero_opt=False \
    dtype=fp32 use_fused=False head_bf16=False \
    lr_init=6e-4 lr_final=6e-5 warmup_tokens=1640448 \
    exit_tokens=144949248 time_budget_min=690 ckpt_every_min=20 resume=none \
    hf_token=$HF_TOKEN        # không --dataset: hf_fetch kéo cả .bin lẫn vocab_map.npz => V221
python3 scripts/kg.py --account 7 watch phamlong123/sow-math-v221-epoch1
```

| | |
|---|---|
| Kernel | <https://www.kaggle.com/code/phamlong123/sow-math-v221-epoch1> (account 7 `phamlong123`, kernelId 140624458) |
| Trạng thái | **COMPLETE, sạch** — `[ddp] all 2 ranks finished cleanly`, `[exit] reached exit_tokens=144,949,248` |
| Batch | micro 6 × 2 GPU = **6.144 tok/step**; `warmup_tokens 1.640.448 ÷ 6.144 = đúng 267 bước` như lịch gốc |
| Model | **V221**, 90.760.704 param — `[vocab] map compact: 65536 -> 221 (distinct=220 max_id=41693, sha1=3d817e1edcb3)`, **khớp** map `data_pkg/vocab_map.npz` local ⇒ cùng một vocab đã chấm |
| Mục tiêu | 1 epoch trọn: `exit_tokens=144.949.248`; `ckpt_every_min=20` ⇒ mất phiên vẫn resume được |
| **Đo thật** | **23.592 bước · 144.949.248 token = 1,0000 pass · `skipped=0` · elapsed 364,9 min = 6,08 h · avg 6,64 kt/s · peak 6,5 GB/GPU** |
| ETA đã chiếu | band **05:25–06:15** (từ §2c 6,84–7,57 kt/s + khởi động ước) — run xong thực tế **~05:56**, **nằm trong band**. Trần phiên 11:21 không đụng tới |
| VRAM | planner dự **7,17 GB**/GPU, đo **6,5 GB** (over-estimate ~10 %); §2c bench cùng shape đo **6,78 GB**. `vram` ở cả ba chỗ là `max_memory_allocated/1e9` ⇒ so được trực tiếp |
| kt/s | train session **6,64** vs bench §2c **6,84–7,57** cùng shape ⇒ chênh **−2,9 %** với đáy dải, **trong** nhiễu giữa session (9,6–17,3 %, §2c) — không phải hồi quy |

### 20.1 KẾT QUẢ — **119/500 = 23,80 %**, in-range **118/118 = 100 %**; epoch V221 đầu tiên, **nhanh hơn 32 %**

```bash
cd 2.1/sow-math
python3 scripts/kg.py --account 7 output phamlong123/sow-math-v221-epoch1 -o kernel_out_v221_epoch1_a7
python3 sow_math_eval.py --weights kernel_out_v221_epoch1_a7/sow-math-fp32-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
```

| | |
|---|---|
| **Cổng 500 câu** | **119/500 = 23,80 %** — chấm trên `sow-math-fp32-final.pth` (363 MB) và trên `ckpt_latest.pt`: **cùng 119/500**, in-range 118/118 cả hai ⇒ artifact và checkpoint là một model |
| In-range / ngoài range | **118/118 = 100 %** / **1/382 = 0,26 %** — trần ngoại suy của nhánh này **không đổi** so với §17.4 (118/118) và §18.1 (117/118) |
| Đối chứng V65536 | §18.1: 17.694 bước · **538,9 min** · 4,52 kt/s · val 0,8871 · **117/500**. Run này: **364,9 min (−32 %)** · 6,64 kt/s (**+47 %**) · val **0,8865** · **119/500** |
| Loss | first 5,4590 → FINAL **val 0,8865 / train 0,8846**, `exp(loss)=2,43`; eval mỗi 1000 bước, **`n_skip 0` ở mọi điểm** |
| Ternary | `[ternary:final]` các ma trận backbone **-1/0/+1 ≈ 33,1–33,8 %** (init 34,5/31,0/34,5) — QAT đi đúng hướng, không sụp về một cực |
| DDP | `param checksum after 23592 steps: 24460.174912` **khớp cả hai rank** |
| Kết luận | **Bốn knob mới (bucket 32 MB, guard bằng `total_norm`, preload, plumbing `accum`) không làm hỏng gate**: số câu đúng *bằng hoặc nhỉnh hơn* hai epoch V65536, với **1/3 thời gian** và **một nửa VRAM** |

**Run này TRẢ LỜI được / KHÔNG trả lời được:**

- **Được — epoch trọn trên code mới, chấm được**: `[done] steps=23592 ... skipped=0 elapsed=364.9min
  avg=6.64kt/s`, gate **119/500**, in-range 118/118. Câu "bucket + guard + preload có làm hỏng số học
  không" trả lời **không**, với bằng chứng là checksum hai rank khớp và `skipped=0` suốt 23.592 bước.
- **Được — preload trên page cache *lạnh* (chỗ trống §6 BENCH)**: trên Kaggle log in
  `preloaded into RAM in 0.1s, 291 MB`, và **0,1 s** đó là toàn bộ những gì còn lại sau khi `hf_fetch` đã
  đọc file một lần ⇒ **page cache đã nóng sẵn do chính đường fetch**. Nên *lời* của preload trên đường
  `hf_token` gần **0**, đúng như cơ chế; nó chỉ còn nghĩa với corpus gắn dạng dataset mà trang bị bị chèn
  RAM. Hệ quả thực dụng: preload **không** phải thứ cần đo lại trên T4.
- **Được — trần ngoại suy vẫn là trần**: 1/382 ngoài range, giống hai epoch V65536 ⇒ thêm một epoch compact
  **không** mở ra khả năng ngoại suy; muốn tiến ở 500 câu phải đổi **dữ liệu/batch số học**, không đổi knob.
- **Không**: *lời* của bucket hoá. `bench_bsz` phải để trống thì run mới là **train** (có `bench_bsz` là
  `run_bench` in lưới rồi `return`), nên cần **một phiên bench riêng** cho trục mới:
  `bench_bsz=6 bench_grad_bucket_mb=0,32` trên 2×T4 — hai arm cùng session, delta in từ ms/step.
- **Không**: `accum_steps`/`tf32` trên sm_75 (cố tình không bật). Muốn đo thì push thêm một phiên
  `bench_bsz=4,6,12 bench_accum=1,2` (`tf32` là per-process nên bench `tf32=True` phải là **cả run**
  bật cờ, không phải một arm trong lưới).

**Chi phí phiên này** (Kaggle account 7): **6,08 h** wall-clock trên 2×T4 (quota tuần của mỗi account là
30 h, §10). Checkpoint về máy: `kernel_out_v221_epoch1_a7/` (`sow-math-fp32-final.pth` 363 MB,
`ckpt_latest.pt` 1,09 GB, `vocab_map.npz`, `train_log.csv` 1.180 dòng + 1 dòng rác, `kernel.log` 133 KB).

**Defect tìm ra khi đọc output — `train_log.csv` có một dòng header RÁC ở cuối file** (dòng 1181, ngay
trước dòng chốt `step=23592`) — **đã sửa và đã ghim bằng test**, hai bullet cuối của mục này. Nguyên nhân
đã lần ra từng dòng trong trainer, **không phải suy đoán**:

- `log_f = open(log_path, "a")` (dòng 6175) chạy trên **mọi rank**, và guard header là
  `if log_f.tell() == 0:` — ở thời điểm mở, file chưa tồn nên **cả hai rank** cùng thấy `tell()==0` và
  cùng ghi header vào **buffer riêng** của stream mình (`open("a")` cho `tell()` bằng kích thước file, đã
  probe: 2 trên file 2 byte, nên đây là race lúc file **còn rỗng**, không phải bug `tell`).
- Mọi **dòng dữ liệu** đều nằm trong `if _rank0()` (6334 và 6371) ⇒ rank 1 không ghi gì thêm; header của
  rank 1 chỉ được flush khi `log_f.close()` (6397) — lúc đó EOF đã ở cuối epoch, nên nó rơi **ngay trước
  dòng chốt**. Một hệ quả phụ: `keep_prev`/resume ghi tiếp vào file cũ thì `tell()!=0` ⇒ từ phiên sau
  **không** có header nữa, tức rác này **không tái lập** và sẽ dễ bị quy nhầm là lỗi file tải về.
- Độc với người đọc: `pandas.read_csv` biến nó thành dòng NaN hoặc làm dtype các cột số thành object;
  `csv.DictReader` trả thêm một bản ghi có `step="step"`. (Đã vấp thật khi thống kê §20.1 — phải lọc
  `str(r["step"]).isdigit()`.)
- Lẽ ra đúng là **một dòng**: `log_f = open(log_path, "a") if _rank0() else None` (kèm `if log_f:` ở
  `close()`), vì mọi chỗ ghi vốn đã là rank 0.
- **Đã sửa** (`sow_math_train_fp32.py:6174-6181` và `6401`): handle chỉ mở trên rank 0, guard header
  thành `if log_f is not None and log_f.tell() == 0:`, `close()` thành `if log_f:`. Không đổi hàng đợi ghi
  nào — mọi chỗ ghi vốn đã nằm trong `if _rank0()`, rank 1 chưa từng đụng vào handle.
- **Test ghim cả hai nửa** (`test_sow_math_fp32.py` §13 — 7 phép kiểm, tổng **148/148 PASS**):
  *cơ chế* tái hiện bằng hai handle thật (cùng thấy `tell()==0` trên file còn rỗng ⇒ header thứ hai rơi
  **sau** các dòng dữ liệu), *điều kiện* resume vẫn đúng một header (`tell()` lấy theo kích thước file
  **lúc mở**), *hành vi* sau khi sửa (một handle ⇒ đúng một header, ở dòng 1), và *static* rằng trainer mở
  file chỉ trên rank 0 + mọi dòng `log_f.write(f"{step}…` vẫn nằm trong block `_rank0()` — thêm một chỗ
  ghi ngoài guard sẽ nổ AttributeError trên rank 1 chứ không im lặng hỏng log.
- **Đo lại thật** (3060, `nproc=1`, smoke 25 bước): `train_log.csv` = **1 header + 2 dòng**, parse sạch
  bằng `csv.DictReader`, `vram_gb` → `float` = 3,18. Máy 1 GPU không chạy được đúng cảnh hai rank, nhưng
  cảnh đó đã nằm ở repro trên; smoke chỉ để chắc đường ghi log thường dùng vẫn còn nguyên.
- File của run §20 **giữ nguyên dòng rác** — nó là bằng chứng, không phải thứ cần tẩy.

**Số đo rút từ `train_log.csv`** (1.180 dòng hợp lệ): `vram_gb` **6,49 GB ở mọi dòng** (không đổi từ
step 20 tới 23.592 —VRAM tái lập tuyệt đối, khớp tinh thần §2c), `kt_s` **median 6,66 · min 6,22 ·
max 7,15**, `n_skip` **tổng 0**, `val_loss` mang trên 1.130 dòng (giá trị cuối 0,8865).

**Lấy kết quả** (sau khi `status` = complete):

```bash
cd 2.1/sow-math
python3 scripts/kg.py --account 7 status phamlong123/sow-math-v221-epoch1
python3 scripts/kg.py --account 7 output phamlong123/sow-math-v221-epoch1 -o kernel_out_v221_epoch1_a7
python3 sow_math_eval.py --weights kernel_out_v221_epoch1_a7/sow-math-fp32-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
```

**Đã kiểm trước khi push** (đúng cái bẫy §18 ghi lại): `hf_token=$HF_TOKEN` viết **thẳng** vào lệnh, không
qua biến trung gian; rồi kiểm file đã bake bằng **độ dài chuỗi** (`len 39`, khớp `os.environ["HF_TOKEN"]`)
chứ không in nội dung ra log — và `kg.py status` trên slug **chưa tồn tại** trả về đúng 403
`kernels.get was denied`, giống hệt slug vô nghĩa, nên 403 ở đây là "chưa có kernel", không phải hết quyền.

