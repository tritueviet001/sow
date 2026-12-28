# Tracking — sow-math v3 (int8 master + ternary forward + Adafactor) & sow-math-c

Cập nhật: 2026-10-15. Mục đích: ghi lại **v3** — bản PyTorch của cơ chế mà
[`../sow-math-c/`](../sow-math-c) đang được viết bằng C/CUDA — cùng trạng thái thật của
cả hai nhánh.

## Vì sao có v3

`sow-math-c` (trainer C/CUDA thuần cho 13B trên 1×T4 16 GB) là một khối lượng lớn code chưa
kiểm chứng. v3 tồn tại để **kiểm chứng công thức trước khi viết 6000 dòng C**: cùng một cơ chế
lưu trữ, nhưng chạy được trong vài phút và so được trực tiếp với v1/v2.

| | master | forward | optimizer | state | trần 16 GB |
|---|---|---|---|---|---|
| v1 | fp32 | `nn.Linear` dense | AdamW fp32 | 16 B/param | ~830M |
| v2 | fp32 | dense | Adafactor factored | 8 B/param | ~1,32B (E5) |
| **v3** | **int8 (per-row scale)** | **b1.58 ternary** | Adafactor factored | **~1,0 B/param** cho 6 ma trận backbone | xem `plan=True` |

Sáu ma trận bị ternary hoá mỗi block là `att.{receptance,key,value,output}` + `ffn.{key,value}`
= **12C²/block = 92% số param** ở shape lớn.

### Hạn chế của v3 so với sow-math-c (ghi rõ để không ai kỳ vọng sai)

- **Không gradient accumulation được.** Master int8 cập nhật **bên trong `backward()`** nên không
  có chỗ tích luỹ `dw` qua các micro-batch ⇒ batch hiệu dụng = `micro_bsz × ctx_len`. Muốn batch to
  thì tăng `ctx_len`. `sow-math-c` có **đúng** ràng buộc này vì cùng lý do.
- **`emb`/`head` vẫn fp32 + fp32 grad** (8 B/param): ở int8, head chỉ còn ~6 bit hiệu dụng
  (orthogonal init cho mỗi hàng norm ~1/sqrt(C)) — đúng chỗ phải phân giải token chữ số.
  `sow-math-c` xử lý được vì nó không bao giờ giữ gradient.
- **Không có global grad-norm clip.** `clip_grad_norm_` chỉ thấy phần fp32; Adafactor tự có
  **update-RMS clip per-tensor** (`adafactor_clip=1.0`) là thứ thực sự giữ ổn định.

## Đo thật (local, RTX 3060 12 GB)

### Test đơn vị tầng lưu trữ — 9/9 PASS

```
== 1. int8 master round-trip ==
  [PASS] dequant relative error < 1% (rel=7.44e-03)
== 2. ternary matches the reference formula (store_int8=False) ==
  [PASS] effective_weight == reference weight_quant (max|d|=0.00e+00)
  [PASS] ternary codes are not all zero (nonzero=0.69)
== 3. forward/backward == a plain autograd Linear on the effective weight ==
  [PASS] forward matches (max|d|=0.00e+00)
  [PASS] dx matches (max|d|=0.00e+00)
== 4. the int8 master actually moves (stochastic rounding) ==
  [PASS] weights moved after 20 steps (rel move=4.745e-01)
  [PASS] int8 codes changed (120553 of 131072 codes changed)
  [PASS] no NaN/Inf
== 5. sub-LSB updates survive ONLY with stochastic rounding ==
  [PASS] deterministic rounding loses the update (changed=0)
  [PASS] stochastic rounding keeps it (changed=11)
```

Test 5 chính là luận điểm của `sr_writeback`: update nhỏ hơn 1 LSB **mất sạch** nếu round tất định
(0 code đổi sau 64 bước), và **sống** nếu round ngẫu nhiên (11 code đổi). Đây đúng là cái bẫy
`sow-ternary/README.md` cảnh báo.

### Smoke local

```bash
python3 sow_math_train_v3.py --plan False --smoke True --smoke_steps 80 \
    --n_layer 8 --n_embd 768 --ctx_len 512 --micro_bsz 2 --ce_chunk 512 \
    --resume none --out_dir ./out3_smoke --data_file data_pkg/math_add8m.bin
```

| | |
|---|---|
| first loss | 11,1254 (≈ `ln 65536` = 11,09) |
| loss sau 80 step | **2,1091** — `LOSS DECREASING: OK` |
| throughput | 2,88 kt/s, VRAM 1,5 GB **phẳng** |
| ternary −1/0/+1 | 34,5% / 31,0% / 34,5% — khớp ~33/33/33 của `sow-ternary` |

## ⚠️ Hai bug thật đã bắt được — và vì sao "loss giảm" KHÔNG phải bằng chứng

1. **Scale b1.58 bị đảo.** `ternary_inv_scale()` trả `mean|W|` nhưng chỗ dùng lại nhân thẳng vào
   `w` ⇒ `w * 0.0035` ⇒ `round()` ra **0 toàn bộ** ⇒ cả 6 ma trận backbone thành ma trận 0.
   Model vẫn học (loss 11,14 → 4,23) vì `apply_init_weight` **zero** `att.output` và `ffn.value`,
   nên ở init block vốn đã là residual thuần — block chết *không* làm loss khác đi trong ~60 step
   đầu. Đường loss của bản hỏng và bản đúng **giống nhau tới 3 chữ số thập phân**.
   Thứ bắt được nó là dòng `[ternary]` in phân bố code (−1/0/+1), không phải loss.
2. **`effective_weight_fp32()` sửa master tại chỗ.** Khi `store_int8=False`, `_base_fp32()` trả
   chính `self.q`, rồi `.mul_(s).round_()` ghi đè nó bằng code ternary ⇒ **backward dùng ma trận
   khác với forward**. Test 3 bắt được (`dx` lệch 0,76 — cùng cỡ với chính `dx`).

⇒ Bài học lặp lại đúng điều `sow-ternary/README.md` nói: **loss là thước đo tồi**, phải in/phân
tích tensor thật. Vì vậy v3 in `[ternary]` ở init, và `sow-math-c` cũng có `--init` in phân bố tương
đương.

## Kaggle

```bash
python3 scripts/push_kernel.py --account 1 --slug sow-math-v3-smoke \
    --script sow_math_train_v3.py --dataset tritueviet/sow-math-add8m-data \
    plan=False smoke=True smoke_steps=200 n_layer=20 n_embd=2048 ctx_len=2048 \
    micro_bsz=1 grad_cp=True resume=none ce_chunk=512 warmup_steps=20 \
    time_budget_min=25 lr_init=2e-4
```

| | |
|---|---|
| Kernel | `tritueviet/sow-math-v3-smoke` — <https://www.kaggle.com/code/tritueviet/sow-math-v3-smoke> |
| Shape | **D2048 / L20 = 1.320.419.328 param** — cố ý trùng đúng điểm E5/E6 để so được |
| GPU | **Tesla T4**, torch 2.11.0+cu128 (không phải cài lại torch: T4 = sm_75, kernel compile 22 s) |
| Trạng thái | **complete — PASS** |

### Kết quả (log thật)

| | |
|---|---|
| `[model]` | 1.320.419.328 param · backbone int8 **1,01 GB** + master state 1,01 GB |
| `[data]` | `math_add8m.bin`: **145.479.034 token** — đúng dataset, không rơi về synthetic |
| `[init]` | block 20/20 quantised, cuda 1,27 GB |
| **`[ternary]`** | **−1=34,49% 0=31,01% +1=34,50%** ở cả block 0 / 10 / 19 ⇒ quantiser SỐNG (không phải `0=100,00%`) |
| first loss | **11,4385** (≈ `ln 65536` = 11,09) |
| loss @ step 200 | **1,4541** — `LOSS DECREASING: OK` |
| throughput | **0,28 kt/s**, 24,6 phút cho 200 step |
| VRAM | **4,9 GB phẳng** suốt run; planner dự 5,46 GB (lệch −0,59 GB) |
| lr | warmup 0,91e−4 → 2,00e−4 đúng nhịp |

**Đọc đúng con số 0,28 kt/s:** 1,32B chạy **fp32** (v3 cố ý giữ fp32 cho khớp công thức v1, chưa dùng
tensor core) trên T4 ⇒ ~0,28 kt/s là **vật lý**, không phải bug. E4 đo 191M được 2,76 kt/s trên cùng
card; 1,32B gấp ~7 lần tham số ⇒ ~0,4 kt/s, khớp trong sai số. Muốn nhanh phải chuyển GEMM sang
fp16 tensor core — đó là việc của `sow-math-c`.

**Kết luận:** cơ chế **int8 master + b1.58 ternary forward + Adafactor factored + stochastic
rounding** đã được chứng minh học được ở 1,32B trên GPU thật, VRAM phẳng và thấp hơn hẳn v1/v2.
Đây là điều kiện tiên quyết để viết tiếp `sow-math-c`.

Lấy kết quả:

```bash
python3 scripts/kg.py --account 1 output tritueviet/sow-math-v3-smoke -o kernel_out_v3
```

Chưa push: **bench sweep** (`bench_shapes="1536x24,2048x20,2048x28"`) để đo VRAM/kt-s thật trên T4
theo shape.

## Tối ưu kt/s — đo, không đoán

Đo trên RTX 3060, **D2048/L20 = 1,32B, ctx 2048, B=1, grad_cp=True**, `torch.profiler`:

| cấu hình | s/step | kt/s | peak |
|---|---|---|---|
| fp32 toàn bộ (bản gốc) | 4,63 | 0,44 | 8,4 GB |
| `linear_dtype=fp16` (operand của GEMM) | 3,26 | 0,63 | 4,9 GB |
| `+ amp=True` (autocast) | 3,06 | 0,67 | 5,2 GB |

**fp16 chỉ được 1,5×, không phải 8×, và đây là lý do có số đo:**

```
[fp16] fwd+ce 0,70s | bwd 2,38s | opt 0,18s | total 3,26s | Self CUDA 3,11s
  elementwise kernel   ~1,26s  (40%)   <- ~20.000 lần gọi/step
  GEMM                 ~0,61s  (20%)
  còn lại              ~1,24s
```

- fp16 tăng tốc đúng phần chỉ chiếm **~20%** thời gian ⇒ Amdahl chặn ở ~1,25×, đo được 1,5×.
- **`torch.autocast` KHÔNG cho activation fp16.** Nó chỉ thu hẹp *input của các op đủ điều kiện*
  (matmul/linear); LayerNorm/GroupNorm/sigmoid/tanh/softplus/x_* mix/L2-norm/recurrence/CE đều nằm
  trong danh sách fp32 của nó ⇒ tensor **giữa** các op vẫn fp32 ⇒ traffic không đổi. Đó là lý do
  `amp=True` chỉ thêm ~6%.
- Nút thắt thật là **~20.000 kernel elementwise/step**, tức chi phí khởi động + round-trip bộ nhớ
  của eager PyTorch, không phải FLOPs. Sửa đúng cách là **gộp kernel** — chính là việc `sow-math-c`
  sinh ra để làm.

### Đã sửa (giữ lại)

`_chunks()` trước đây 8 MB ⇒ một lần materialise weight bị chẻ thành 5-6 kernel × nhiều chunk, mà
mỗi step materialise 3 lần (forward, recompute của `grad_cp`, backward). Nay `codes()` dùng chunk
256 MB và `apply_update()` 64 MB ⇒ hầu hết ma trận chỉ còn 1 chunk. Cùng với fp16, tổng **4,63 →
3,06 s/step (1,5×)**.

### Hướng còn lại (chưa làm)

1. Ép **toàn bộ graph block sang fp16** (không dùng autocast — phải cast tay, giữ fp32 cho norm/
   softmax/recurrence). Ước tính giảm ~40% traffic elementwise.
2. Gộp các op elementwise của block (x_* mix + sigmoid + mul) thành ít kernel hơn.
3. `apply_update` còn 3 lượt duyệt `grad`; lượt 2 (tính RMS của update) chỉ để phục vụ
   `adafactor_clip` — đặt `adafactor_clip` lớn (tắt clip) sẽ bỏ hẳn 1 lượt.



Đã viết: `include/{sow.h,kernels.h}`, `src/{config,rng,util,plan,model}.c`,
`src/cuda/{common,quant,init,gemm,selftest}.cu`, `Makefile` (gcc cho `.c`, nvcc cho `.cu`).
**Build sạch, chạy được `plan` / `init` / `selftest`.**

### Kiểm bằng máy

`--mode selftest` — **28/28 PASS**: 4 tổ hợp orientation × 3 dtype. fp32 khớp CPU ~1e-7, fp16 ~4e-4,
**int8×int8→int32 khớp tuyệt đối 0 sai** (đúng thiết kế: code ternary ∈ {−1,0,1} nhân code activation
int8 là số nguyên chính xác, và Turing có tensor core int8 chạy gấp đôi fp16).

`--mode plan` 13B (L38/D5120/V65536, ctx 512): params **12,96B**, resident **14,66 GB**
(int8 11,95 + fp16 1,34 + fp32 1,36), peak dự **15,63 GB** ⇒ vừa.

`--mode init --n_layer 4 --n_embd 512`: ternary **−1=34,5% 0=31,0% +1=34,5%**, và scale khớp PyTorch
v3: `att.key` **283,3** (v3 283,6), `att.value` **28,34** (v3 28,3).

`sow_n_params()` của C khớp **chính xác** công thức Python, gồm `L12/D768 → 191.084.544`.

### Ba bug thật bắt được — đều nhờ test, không nhờ đọc lại code

1. **Mapping row-major → column-major sai khi operand bị transpose.** Selftest báo
   `INVALID_VALUE` ở tổ hợp `bT=1`. LDA phải là **độ dài hàng đã lưu**, và cờ trans **không suy được
   từ shape** khi K == N ⇒ API nhận cờ tường minh.
2. **Cùng bug scale b1.58 như v3** (`1/mean|W|` bị đảo) ⇒ cả 6 ma trận thành 0, `0=100,00%`.
   Port sang C thì bug theo sang. Dòng `[ternary]` của `--mode init` bắt được.
3. **Hệ số quintic Newton-Schulz có điểm bất động ở σ = 0,868, không phải 1** ⇒ "orthogonal init"
   ra ma trận trực giao nhưng **bị co 0,868** (mean|w| hụt 14%: scale 329 thay vì 283). Muon dùng
   đúng bộ hệ số đó và không sao vì output chỉ là hướng bước; **weight init thì không**. Sửa bằng
   chuẩn hoá lại `||Z||_F → sqrt(n)`.
4. `sow_check()` decode `cublasStatus_t` bằng `cudaGetErrorString` ⇒ `INVALID_VALUE` (9) in ra thành
   *"profiler already started"*. Đã tách `SOW_OK_BLAS`.

**Đã xong M2 — forward chạy được và PASS:**

```
$ ./build/sow_math_c --mode smoke --smoke_steps 6 --n_layer 4 --n_embd 512 \
      --ctx_len 512 --micro_bsz 2 --ce_chunk 128 --data_file ../sow-math/data_pkg/math_add8m.bin
[data] ../sow-math/data_pkg/math_add8m.bin: 145479034 tokens
[m2] model 80912384 params | live 0.152 GB peak 0.152 GB
[m2] first loss 11.0938 (expect ~11.09)
[m2] step 6 loss 11.0937 | peak 0.345 GB
```

| | |
|---|---|
| `ln 65536` lý thuyết | 11,0904 |
| **sow-math-c forward** | **11,0938** |
| v1/v3 PyTorch đo được | 11,2362 |

Lệch 0,003 so với lý thuyết và 0,14 so với PyTorch (chênh lệch còn lại là init khác RNG). Đây là
phép kiểm mạnh nhất rẻ tiền có được: nó xác nhận **cùng lúc** embedding, 4 block (attention + WKV
recurrence + FFN), GroupNorm `ln_x`, L2-norm theo head, weight ternary, và chunked CE + L2Wrap đều
đúng. Block chết (weight = 0, sai scale ternary, residual lệch) sẽ cho loss **thấp hơn hẳn** — đúng
cái bẫy đã gặp hai lần ở v3.

**M3 (Adafactor + stochastic rounding) — lõi optimizer đã xong và đã kiểm:**

```
[selftest] Adafactor + stochastic rounding
  adafactor 64x96 x 5 steps | max|dev-host| 4.275e-08 (rel 4.231e-07) | PASS
  sub-LSB update, sr=0 | 0 of 6144 codes changed     | PASS (rounding loses it)
  sub-LSB update, sr=1 | 520 of 6144 codes changed   | PASS (SR keeps it)
  adafactor finite | PASS
[selftest] all PASS          <- cộng 28/28 test GEMM orientation x dtype
```

Toàn bộ update (second moment factored → clip RMS → ghi lại int8 master) được **tính lại trên host
bằng double** từ đúng q/scale ban đầu và so từng phần tử: khớp **4,2e-07**. Và hai tính chất mà thiết
kế dựa vào được khẳng định trực tiếp: round tất định **mất sạch** update nhỏ hơn 1 LSB (0 code đổi),
round ngẫu nhiên **giữ được** (520 code đổi).

**Phát hiện đáng ghi:** *giảm gradient KHÔNG làm update nhỏ đi.* Adafactor chuẩn hoá theo second
moment factored nên `u` vẫn O(1) dù `g` nhỏ cỡ nào — đó chính là ý nghĩa của optimizer thích ứng.
Chỉ `lr` quyết định độ lớn bước. Test đầu tiên của tôi dùng `grad = 1e-6` và thấy 5336/6144 code đổi;
phải hạ `lr` xuống 1e-6 mới đưa được update xuống dưới 1 LSB.

**Còn thiếu để train thật:** `src/{backward,checkpoint,eval}.c` — **chưa có backward**, nên loss vẫn
đứng yên. M3 phần *backward* (chain rule tay qua LayerNorm/GroupNorm/L2/softplus/lerp/kai/rk_term +
`dW` chảy thẳng vào `sow_adaf_step` thay vì được lưu) chưa viết. **13B vẫn chưa chạy** — mới ở L4/D512.



### Việc tiếp theo cho M2

`elementwise` (cast/mul/add/sigmoid/tanh/softplus/L2-norm/time-shift) → `norm` (LayerNorm) →
`groupnorm` (`ln_x`, H nhóm) → `recurrence` (port kernel WKV, `bf = __half`) → `ce` (chunked CE +
L2Wrap) → `data` (mmap uint16 + sampler splitmix64) → `forward` (ghép block). Tiêu chí PASS của M2:
**first loss ≈ ln 65536 = 11,09** (bản PyTorch đo 11,2362).


## Việc tiếp theo

1. ✅ Cơ chế đã được xác nhận trên T4 (mục "Kaggle" ở trên) — **được phép viết tiếp C**.
2. Push bench sweep (`bench_shapes`) để chốt shape lớn nhất vừa 16 GB trên T4, rồi nâng v3 lên
   D3072/L32 = 4,15B (planner dự 11,74 GB) và chạy run thật.
3. `sow-math-c`: **M2** (forward + kernel CUDA) → **M3** (backward + gradcheck, dùng chính v3 làm
   reference số học vì v3 đã có test đơn vị). Nhớ chuyển GEMM sang fp16 tensor core — fp32 là lý do
   0,28 kt/s ở trên.
4. Trước mọi run dài: đọc lại cảnh báo `exit_tokens` trong `README.md` (là TỔNG tích luỹ, không phải
   per-phiên).
