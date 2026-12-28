# sow-math bf16/fp32 — ternary BitNet b1.58

Nhánh thứ ba của **cùng một thí nghiệm** (cùng model math, cùng data `ADD_base_8M`, cùng harness):

| | master | forward | kernel recurrence | optimizer |
|---|---|---|---|---|
| [`2.0/sow-math`](../../2.0/sow-math) | fp32 | `nn.Linear` dense | fp32 | AdamW fp32 |
| [`sow-ternary`](../../../son-of-wall/sow-ternary) | fp32 | b1.58 ternary + STE | fp32 | AdamW fp32 |
| **`2.1/sow-math`** (đây) | fp32 | **b1.58 ternary + STE, bf16** (hoặc fp32) | **bf16** (hoặc fp32) | AdamW fp32 |

Ba nhánh chỉ khác nhau **một biến** ở mỗi bước, nên chênh lệch đọc được thẳng thành “giá của ternary”
và “lãi của một dtype hẹp + gộp kernel”. Hai nhánh cũ **giữ nguyên, không sửa** — chúng là baseline và
là nguồn sự thật về số học.

> **HAI MODE, KHÔNG CÓ `auto`: `dtype="bf16"` (mặc định) và `dtype="fp32"`.**
> `bf16` chỉ được nhận khi card có **tensor core bf16 thật** (sm_80+); card **không có** (T4 sm_75,
> V100 sm_70) bị **in lý do rồi ÉP về fp32** — không rơi về fp16, và **cũng không** dùng bf16 mô phỏng.
> Lý do: `torch.cuda.is_bf16_supported()` từ torch ~2.9 tính **cả bf16 mô phỏng** nên trả `True` cả trên
> T4, và chính vì thế run T4 ngày 2026-10-20 gắn nhãn "fp32" lại train bằng bf16 suốt 10.638 bước
> (`RUNS.md §14.2`) — nên trainer không hỏi torch nữa mà hỏi **compute capability** (`bf16_native()`).
> `fp16` không phải mode (dải số 5 bit của nó làm mọi epoch ra 0/500), xin `dtype=fp16` là `SystemExit`.
> Master weight + AdamW **luôn fp32**. **Toàn bộ số đo + tham số khuyến nghị: [`BENCH.md`](BENCH.md)**;
> code: `resolve_dtype()` trong [`sow_math_train_fp32.py`](sow_math_train_fp32.py).

## dtype policy: `bf16` / `fp32` (đúng 2 mode)

| `dtype` | ý nghĩa |
|---|---|
| `bf16` (mặc định) | bf16 **khi `bf16_native()` = card có tensor core bf16 thật (sm_80+)**; không có ⇒ **ép về fp32** kèm lý do in ra |
| `fp32` | eager thuần fp32 — **tái tạo đúng số học `sow-ternary`** |

- **Không có `auto`.** Nó đã bị bỏ vì che mất việc bạn đang chạy đường nào; `dtype=auto` ⇒ `SystemExit`
  kèm lý do. Nay chỉ có 2 mode, và mode `bf16` tự nói ra khi nó không dùng được.
- **fp16 không phải mode.** Xin `dtype=fp16` ⇒ `SystemExit`. Nó từng là bản đầu của nhánh này và đã
  nghỉ: dải số 5 bit không chứa nổi residual stream (xem dưới).
- **Kernel fused là bf16-only**: khi resolve ra fp32, trainer **tự tắt** `use_fused` **và** `head_bf16`
  (kèm 2 dòng in ra).
- **Master weight + AdamW luôn fp32**; chỉ *đường compute* (activation, operand GEMM, kernel) mới thu hẹp.

### Vì sao `auto` bị bỏ (giữ lại vì đây là cái bẫy đã tốn một phiên)

Trước 2026-10-21, `resolve_dtype()` (nay ở `sow_math_train_fp32.py`, tìm `bf16_native`) gate bằng
`torch.cuda.is_bf16_supported()` và có nhánh `auto`. Nhánh fallback **có thật**, nhưng **phép dò thì
không đáng tin**: trên run T4 thật (`sow-math-fp32-epoch1`, torch 2.11.0+cu128) nó trả **`True` trên
sm_75** (bf16 *emulation*), nên `auto` resolve ra **bf16** và **nhánh fp32 đã không được đi qua**:

```
[dtype] resolved bf16 (bf16_supported=True, sm_75) | fused=False | master + optimiser stay fp32
```

Hệ quả: A/B "fp32 để khớp `sow-ternary`" **đã không xảy ra** — run thực tế là **bf16 eager** suốt 10.638
bước (`RUNS.md §14.2`). Nay `auto` **không còn tồn tại**, và phép dò đã đổi sang **compute capability**
(`major >= 8`) đúng như cách sửa cần thiết; xin `dtype=auto` ⇒ `SystemExit` kèm lý do. Chi tiết ở
[`RUNS.md §14.5`](RUNS.md) và [`BENCH.md`](BENCH.md).

### Vì sao bỏ fp16

Dải số fp16 (exponent 5 bit) không chứa nổi residual stream của model này: qua độ sâu nó đi tới ~3e4
(nhánh channel-mix `relu(k)²@v` khuếch đại), nơi ULP fp16 đã là 16 ⇒ forward fp16 lệch fp32 **6–42 %
(hidden) / 18–54 % (logits)** ⇒ **cả 3 epoch fp16 đầy đủ đều kết ở 0/500** dù master sạch. bf16 có
exponent 8-bit như fp32 nên **không thể tràn** (đo trên T4: 44,9 % một epoch đã **103/118 = 87,29 %**
in-range), và đó là lý do nhánh này dùng bf16 — nhưng chỉ trên card **có tensor core bf16 thật**. Log
fp16 cũ nằm trong git history + [`RUNS.md`](RUNS.md).

## Run Kaggle T4 — `sow-math-fp32-epoch1` (phiên 1 **đã xong**)

| | |
|---|---|
| Kernel | <https://www.kaggle.com/code/tritueviet/sow-math-fp32-epoch1> |
| Preset | `python3 scripts/push_fp32_epoch1.py` |
| Trạng thái | **complete** — phiên 1 chạm `time_budget_min` ở 44,9 % một epoch |

```
resolve_dtype THỰC TẾ: bf16 (bf16_supported=True, sm_75)   <- KHÔNG phải fp32 như preset kỳ vọng
use_fused=False · head_bf16=False · micro_bsz=12 · ctx 512 · grad_cp=True
lr_init=6e-4 · lr_final=6e-5 · warmup_steps=267 · resume=none · machine-shape=NvidiaTeslaT4
```

| đo được | |
|---|---|
| Thời gian | 10.638 bước · **65.359.872 token** (44,9 % một epoch) · 690,1 min · **avg 1,61 kt/s** · 5,2 GB |
| Loss | 11,2411 → **0,903** (EMA) — khoẻ, đúng đà |
| `[ternary:final]` | −1=33,20 % 0=33,64 % +1=33,16 % (master sạch) |
| Chấm `--bitnet` | **103/500 = 20,60 %** · in-range ±999 **103/118 = 87,29 %** · ngoài ±999 0/382 |
| Chấm `--fp32-eval` | 0/500 (bỏ ternary ⇒ master thô không phải model; kỳ vọng với QAT) |

**Đọc đúng:** bf16 **chạy được** — ở 44,9 % epoch đã 87,29 % in-range (nhánh fp16 trước đây: **0/500 sau
cả 3 epoch**), loss 0,903 so với tham chiếu `sow-ternary` 0,885. Và **cấu hình này là bản chậm nhất
trong mọi tổ hợp**: preset ghim `use_fused=False` + `head_bf16=False` + `grad_cp=True`, đúng những công
tắc nhanh nhất bị tắt ⇒ 1,61 kt/s thay vì **2,54 kt/s** ở cùng bsz 12 và **2,65 kt/s** ở bsz 24
(**+65 %**, 1 epoch 15,3 h = 2 phiên thay vì 25,1 h = 3 phiên).

⚠️ Hai con số 2,54/2,65 đó là của **bf16 mô phỏng** — đường mà **`dtype` nay không còn cho chọn trên T4**:
mode `bf16` chỉ nhận trên card có tensor core bf16 thật, nên T4 bị ép về **fp32 (1,67 kt/s, bsz 8)**. Đây
là đánh đổi có ý thức: chọn đúng dtype hơn là chọn nhanh, và nó khiến **8 kernel fused không còn chạy
được trên T4**. Bảng đầy đủ cả hai đường: [`BENCH.md`](BENCH.md).

**Run 2 GPU đã xong — 1 epoch trọn trong 1 phiên:**
[`thongminhyeunu/sow-math-fp32-2gpu`](https://www.kaggle.com/code/thongminhyeunu/sow-math-fp32-2gpu)
— `nproc=2 · per-GPU micro_bsz=8 · fp32`, **17.759 bước / 145.481.728 token / 559,4 min (9,32 h) /
avg 4,34 kt/s** (2,6× của 1 GPU), loss **0,8859**, và chấm `--bitnet`:

| | |
|---|---|
| exact-match | **118/500 = 23,60 %** |
| trong ±999 | **118/118 = 100,00 %** |
| ngoài ±999 | 0/382 = 0,00 % |

**Trùng khớp tham chiếu** dense fp32 `2.0/sow-math` (118/500, 118/118 in-range) và ternary fp32
`sow-ternary` (loss 0,885) — trong khi **cả 3 epoch fp16 đều 0/500**. Chi tiết: [`RUNS.md §17`](RUNS.md).

**Run đang chạy (2026-10-22):** [`thongminhyeunu/sow-math-fp32-2gpu-epoch`](https://www.kaggle.com/code/thongminhyeunu/sow-math-fp32-2gpu-epoch)
— cùng phần cứng và cùng tham số tốc độ, nhưng **data order đã sửa** (`sampler=epoch`: mỗi cửa sổ đúng 1
lần, thay vì random có hoàn lại chỉ phủ **63,14 %**) và **có val loss held-out** trong loop lần đầu tiên.
Toàn bộ 8 lỗi của luồng train và cách kiểm chứng: [`RUNS.md §18`](RUNS.md).

Nối tiếp phiên 1 (giữ nguyên batch tham chiếu 6.144 tok/step) thì push lại y nguyên kernel với
`--kernel-source tritueviet/sow-math-fp32-epoch1` và `resume=""` để chạy tiếp từ `ckpt_latest.pt`:

```bash
cd 2.1/sow-math
python3 scripts/kg.py --account 1 status tritueviet/sow-math-fp32-epoch1
python3 scripts/kg.py --account 1 output tritueviet/sow-math-fp32-epoch1 -o kernel_out_fp32_epoch1
#   -> train_log.csv (step,loss,lr,kt_s,tokens,vram_gb,elapsed_min), kernel.log, ckpt,
#      sow-math-bf16-final.pth   <- tên file theo dtype THẬT (bf16), không phải ...-fp32-final.pth
python3 sow_math_eval.py --weights kernel_out_fp32_epoch1/sow-math-bf16-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500 --bitnet
```

Số đo đầy đủ của cả 3 phiên fp16 + phiên bf16 này: [`RUNS.md §13–§14`](RUNS.md); log chấm:
[`runs/kaggle-bf16-ep1-eval-bitnet.txt`](runs/kaggle-bf16-ep1-eval-bitnet.txt).

## Bộ kernel fused (bf16)

`V3_TRACKING.md` (2.0) đo trên nhánh v3 (D2048/L20 = 1,32B) và chỉ ra nút thắt **không phải FLOPs**:
`elementwise ~1,26s (40 %)` so với `GEMM ~0,61s (20 %)` ⇒ thu hẹp dtype một mình chỉ được ~1,5×, cách sửa
đúng là **gộp kernel**. Đó là việc 8 kernel trong [`kernels/`](kernels/README.md) làm — bộ mà
`RWKV-v7/train_temp/README.md` gọi là đường nhanh nhất (`rwkv7_clampw_v3` + `*_bf16_v5` + `*_v1`):

| kernel | thay cho, trong block |
|---|---|
| `sow_recurrence_bf16` | clamp decay + recurrence WKV-7 |
| `sow_tmix_mix6_bf16` | time-shift + 6 mix `x_*` |
| `sow_tmix_kk_pre_bf16` | `kk = k*k_k`, chuẩn hoá L2, `k = k*(1+(a-1)*k_a)` |
| `sow_tmix_a_gate_bf16` | `a = σ(a0 + (xa@a1)@a2)` |
| `sow_tmix_vres_gate_bf16` | `v = v + (v_first-v)·σ(v0 + (xv@v1)@v2)` |
| `sow_tmix_lnx_rkvres_xg_bf16` | GroupNorm `ln_x` + số hạng `r_k` + `x·g` |
| `sow_cmix_bf16` | cả channel mix |
| `sow_l2wrap_ce_bf16` | CE + L2Wrap |

Nguồn upstream **vốn đã là bf16**, nên bản ở đây gần như nguyên văn: `kernels/README.md` ghi cách kiểm
bằng `diff` (giờ **không còn dòng dtype nào**, chỉ còn header + **4 khác biệt có chủ ý**) — đáng chú ý
nhất: `atomicAdd(float2*)` là sm_90+ nên **nguồn upstream không build được cho 3060**, phải thay bằng hai
atomic thành phần.

## Đo thật — RTX 3060 (sm_86), L12/D768/V65536, ctx 512, corpus thật

| nhánh | `micro_bsz` | `grad_cp` | kt/s | peak VRAM | loss `11,24…` → |
|---|---|---|---|---|---|
| **bf16 fused** (`dtype=bf16`, card sm_80+) | 12 | False | 8,90 | 9,14 GB | 5,257 (@30) |
| **bf16 fused** | **18** | False | **9,30–9,34** | 11,85 GB | — |
| **bf16 fused** | 20 | False | **OOM** (12 GB) | — | — |
| bf16 fused | 12 | **True** | 7,16 | 4,01 GB | — |
| bf16 fused | 32 | True | 7,61 | 4,97 GB | — |
| fp32 eager | 4 | False | **4,03** | 8,23 GB | 5,305 (@30) |
| fp32 eager | 16 | True | 3,68 | 5,43 GB | 4,193 (@40) |

Quét đầy đủ (3060 + Kaggle T4, mọi tổ hợp `micro_bsz` × `grad_cp` × `ce_chunk`, kèm tham số khuyến nghị
theo từng card): **[`BENCH.md`](BENCH.md)**. Ba điểm đáng nhớ: **bf16 nhanh hơn fp32 +132 %** (9,34 so
với 4,03), **`grad_cp` tốn 19–23 % kt/s** khi VRAM còn chỗ, và kt/s **bão hoà ở bsz 16–18**.

Planner dự bsz12 bf16 9,18 GB — đo 9,14 GB. “Toán không đổi” được kiểm bằng **so tensor**, không bằng
đường loss: `test_sow_math_fp32.py` **44/44 PASS**, §0 kiểm chính sách dtype (bf16 bị ép về fp32 khi card
không có tensor core thật, `auto` và `fp16` bị từ chối), §7 chạy **fused vs eager, cùng trọng số, cùng batch,
3 batch** — loss lệch **2,2e-4**, **grad từng tham số lệch tối đa 3,6 %** (phần lệch còn lại là do bf16,
không phải sai kernel; trên sm_75 chưa chạy lại phép kiểm này — xem `BENCH.md` §6).

## Dataset — HuggingFace `tritueviet/sow-math`

Trainer **tự lấy** `data_pkg/math_add8m.bin` từ Hub nếu không tìm thấy file local (thứ tự tìm:
`./data_pkg*/`, `../2.0/sow-math/data_pkg*/`, `/kaggle/input/**`). Repo là **private** nên cần `HF_TOKEN`
(hoặc `hf auth login`).

| | |
|---|---|
| file | `math_add8m.bin` — **290.958.068 B = 145.479.034 token** uint16 |
| sha256 | `a6ee78ddcc2340296c1f8b7c450f7cd376338a011939ef9e6d3b4b2c7e4886c1` |
| nội dung | 7.992.002 document, vét hết (a,b) ∈ [−999,999]² × {+,−}, template cố định |
| shuffle | seed 42 (json2bin) — **bắt buộc**: file gốc xếp theo thứ tự toán hạng |

Bản này **trùng byte** với `2.0/sow-math/data_pkg/math_add8m.bin`, nên 2.0 và 2.1 train trên **đúng
cùng batch**.

## Chạy

```bash
cd 2.1/sow-math

# 0) planner: bảng ngân sách VRAM + dtype đã resolve, không cần GPU, không cần data
python3 sow_math_train_fp32.py --plan True

# 1) test: dtype policy, quantizer, lớp GEMM thu hẹp, quy ước decay, từng kernel, fused-vs-eager
python3 test_sow_math_fp32.py            # 44 test; lần đầu biên dịch 8 kernel bf16 (~3 phút)

# 2) smoke local: dtype=bf16 -> bf16 fused trên Ampere (3060); trên T4 mode bf16 bị ÉP về fp32
#    (kèm 2 dòng in lý do) -> xem BENCH.md
python3 sow_math_train_fp32.py --smoke True --smoke_steps 30 --micro_bsz 12 \
    --resume none --out_dir ./out_smoke

# 3) A/B dtype trên cùng data (mỗi lệnh ~1 phút sau khi kernel đã cache)
python3 sow_math_train_fp32.py --smoke True --smoke_steps 30 --micro_bsz 12 --dtype bf16 --use_fused True  --out_dir ./out_fused
python3 sow_math_train_fp32.py --smoke True --smoke_steps 30 --micro_bsz 12 --dtype bf16 --use_fused False --out_dir ./out_bf16
python3 sow_math_train_fp32.py --smoke True --smoke_steps 30 --micro_bsz 12 --dtype fp32 --out_dir ./out_fp32

# 4) bench: quét micro_bsz × (fused bật/tắt) bằng ĐÚNG training step thật rồi exit
#    -> chọn micro_bsz/grad_cp cho card của mình: xem bảng "Tham số khuyến nghị" ở BENCH.md
python3 sow_math_train_fp32.py --smoke True --bench_bsz 4,8,12,16 --bench_fused 1,0 \
    --bench_steps 20 --resume none --out_dir ./out_bench

# 5) Kaggle: preset run 1 epoch trên T4 (ghim sẵn cấu hình + quota)
python3 scripts/push_fp32_epoch1.py
python3 scripts/kg.py --account 1 status tritueviet/sow-math-fp32-epoch1
```

Mở [`viz/dataflow.html`](viz/dataflow.html) bằng browser để xem một bước train đi qua 6 tầng
(ổ đĩa → mmap → queue CPU → PCIe → VRAM → SM), kèm bảng VRAM và bảng đo thật.

## Tham số mặc định

| Mục | Giá trị |
|---|---|
| Model | L12 / D768 / head 64 / FFN 4C / vocab 65536 = **191.084.544 param** |
| Weights | BitNet **1.58-bit ternary** (6 ma trận/block), QAT + STE; emb/head/LoRA/norm giữ fp32 |
| Precision | **2 mode: `dtype="bf16"` (mặc định) và `dtype="fp32"`** — không có `auto`, không có `fp16`. `bf16` chỉ nhận trên card có tensor core bf16 **thật** (sm_80+); card khác (T4 sm_75, V100 sm_70) bị **ép về fp32** kèm lý do in ra |
| Dtype dùng ở đâu | **bf16/fp32 cho operand GEMM + kernel**; **fp32 cho residual stream + master + optimizer + norm + CE** |
| Batch mặc định | ctx 512 × `micro_bsz` 12 = 6.144 token/step (giống 2.0 và sow-ternary) — **giữ để ba nhánh so được với nhau**; nhanh nhất theo đo: **18** (3060 12 GB, bf16) / **8** (T4 16 GB, fp32) |
| `grad_cp` | **False** (nhanh hơn 19–23 %); chỉ bật khi buộc phải nhét batch lớn hơn vào VRAM |
| `ce_chunk` | 2048 — đo: 1024 chậm hơn, 4096 OOM ở bsz 18 |
| Optimizer | AdamW **fp32** (0.9, 0.99, eps 1e-18), 3 nhóm lr (`att.w0` ×2, weight 2D có decay) |
| Kernel | 8 kernel fused **bf16** (4 extension, cache `<out_dir>/torch_ext`); chỉ bật khi dtype resolve ra bf16 |
| `nproc` | **1** (mặc định, hành vi cũ). **2** = data-parallel qua **2 GPU** — session T4 của Kaggle thật sự có 2 GPU ([`RUNS.md §14.6`](RUNS.md)); `micro_bsz` khi đó là **mỗi GPU** nên batch toàn cục ×2, và 2 GPU **không tốn thêm quota** (`RUNS.md §16`) |

Số đo đứng sau các dòng trên: [`BENCH.md`](BENCH.md).

## File trong folder

| File | |
|---|---|
| `sow_math_train_fp32.py` | trainer 1-file (dtype policy + nhúng 8 kernel bf16 + bản inline của quantizer) — file push lên runner |
| `sow_math_fp32_quant.py` | `BitLinear`/quantizer bản chuẩn (import + test được); trainer nhúng bản sao vì script kernel chỉ upload 1 file |
| `test_sow_math_fp32.py` | test đối chiếu: **dtype policy**, quantizer, STE linear, quy ước decay, recurrence bf16-vs-fp32, kernel, fused-vs-eager |
| `kernels/` | **nguồn sự thật** của 8 kernel **bf16** (.cu/.cpp) + `README.md` map upstream + cách kiểm bằng `diff` |
| `cuda/` | kernel recurrence fp32 của `2.0/sow-math` (nguyên văn) — đường tái tạo số học `sow-ternary` |
| `viz/dataflow.html` | sơ đồ luồng dữ liệu disk → RAM → CPU → VRAM → GPU, có animation |
| `BENCH.md` | **bản tổng hợp số đo kt/s** (3060 + Kaggle T4): mọi tổ hợp `micro_bsz` × `grad_cp` × `ce_chunk`, hiệu ứng từng công tắc, và **tham số khuyến nghị theo từng card** |
| `FP32_TRACKING.md` | log kỹ thuật: cơ chế, số đo, bug đã bắt, hạn chế, việc tiếp theo |
| `RUNS.md` | **lịch sử chạy** — §14 là bản hiện tại (bench + chấm run T4); §13 = port bf16; §1–§12 là lịch sử fp16 đã nghỉ |
| `runs/` | `train_log.csv` / log kernel gốc của từng run (kèm README giải thích) |
| `sow_math_data.py` | dataset: `download` / `gen` / `tokenize` / `verify` / `upload` |
| `sow_math_{infer,chat,eval,quant,packed_io,prepare}.py` | inference / chat / chấm điểm / ternary hoá post-hoc / format packed |
| `tokenizer/`, `eval_data/` | tokenizer TRIE + vocab 65536, và 5 fixture test |
| `scripts/` | `push_kernel.py` + `push_fp32_epoch1.py` (Kaggle), `kg.py` (API runner), `embed_kernels.py`, `make_eval_kernel.py` |

> `sow_math_train_fp32.py` **nhúng nguyên văn** `kernels/*` và bản inline của `sow_math_fp32_quant.py`.
> Sửa một chỗ nhớ chạy `python3 scripts/embed_kernels.py`; `test_sow_math_fp32.py` có bước
> `embed_kernels.py --check` để bắt bản nhúng bị cũ.

## Chưa làm / hạn chế

Xem [`FP32_TRACKING.md`](FP32_TRACKING.md) và [`BENCH.md §6`](BENCH.md). Ngắn gọn: planner chỉ là **ước
lượng thành phần** (chưa fit từ điểm đo), **`fused` vs `eager` chưa được đối chiếu trên sm_75** (T4 mới
chỉ đo tốc độ — test §7 chạy trên sm_86), và còn ~40 % thời gian bước nằm ở phần elementwise chưa gộp.
**Một session Kaggle T4 là 2 GPU** (đã đo: `device_count = 2`, 2× T4 15,6 GB — [`RUNS.md §14.6`](RUNS.md)),
nhưng trainer **chưa có DDP** nên chỉ dùng GPU 0; kế hoạch + tính toán cho 2 GPU ở [`RUNS.md §16`](RUNS.md)
(ước 3,2 kt/s, 1 epoch 12,6 h = 2 phiên, quota không tăng vì T4×2 tính 1 h quota/1 h wall-clock).

## Attribution

b1.58 từ [microsoft/BitNet](https://github.com/microsoft/BitNet) (MIT); 8 kernel từ
[BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM) `RWKV-v7/train_temp/cuda` (Apache-2.0). Xem
[`NOTICE`](NOTICE) và [`kernels/README.md`](kernels/README.md).
