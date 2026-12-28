# sow-v2.0 — nghiên cứu dataset & thí nghiệm LM số học

Repo gồm ba mảng, cộng một tool Rust vendored ở gốc repo (`json2bin/`):

| | |
|---|---|
| **[`2.0/sow-math/`](2.0/sow-math/)** | trainer fp32 thuần cho task số học `ADD_base_8M` (L12/D768, **191.084.544 param**) + pipeline dataset, gồm một tokenizer Rust đã fork. **README đầy đủ: [`2.0/sow-math/README.md`](2.0/sow-math/README.md)** |
| **[`2.1/sow-math/`](2.1/sow-math/)** | **ternary BitNet b1.58 trên đường compute bf16 (hoặc fp32)** + **8 kernel fused port từ RWKV-v7 `train_temp`**, cho **RTX 3060 (sm_86) / T4 (sm_75)**. Cùng model/data/harness với 2.0, chỉ khác dtype + gộp kernel. **fp16 đã nghỉ** — dải số của nó không chứa nổi residual stream của model, cả 3 epoch fp16 đều 0/500. `dtype` có **đúng 2 mode: `bf16` và `fp32`** (không còn `auto`): mode `bf16` chỉ nhận trên card có **tensor core bf16 thật** (sm_80+), còn T4 (sm_75) bị **ép về fp32** — vì `is_bf16_supported()` từ torch ~2.9 tính cả bf16 **mô phỏng** nên trả `True` ở đó, và chính vì thế một run T4 gắn nhãn "fp32" đã lỡ train bằng bf16 suốt 10.638 bước. Đo trên 3060: bf16 fused **9,34 kt/s / 11,85 GB** (bsz 18), fp32 eager **4,03 kt/s / 8,23 GB**; trên **2×T4** (một session Kaggle là 2 GPU, `nproc=2` data-parallel): **4,34 kt/s, 9,32 h/epoch**, và 1 epoch đạt **118/500 = 23,60 %** với **118/118 = 100 %** in-range — trùng khớp tham chiếu dense fp32. Có test đối chiếu từng kernel + dtype policy (**44/44 PASS**); số đo + tham số khuyến nghị ở [`BENCH.md`](2.1/sow-math/BENCH.md), log ở [`FP32_TRACKING.md`](2.1/sow-math/FP32_TRACKING.md) và [`RUNS.md`](2.1/sow-math/RUNS.md) §13–§17 |
| **[`2.0/sow-math-c/`](2.0/sow-math-c/)** | **trainer C/CUDA không dùng PyTorch** cho cùng model RWKV-7 đó, nhắm 13B trên 1×T4 16 GB: master int8 + forward b1.58 ternary + Adafactor + stochastic rounding. Trạng thái: **M2 forward PASS**, **M3 optimizer PASS**; **chưa có backward**. Log đầy đủ: [`2.0/sow-math/V3_TRACKING.md`](2.0/sow-math/V3_TRACKING.md) |
| **[`2.2/sow-math/`](2.2/sow-math/)** | **engine train C/C++/CUDA thuần, không PyTorch lúc chạy** (chỉ `libcudart` + `libcublas`) — port của **đúng nhánh fp32-eager 2.1**, tham khảo cấu trúc `kong13661/rwkv.c`. Autograd arena + caching allocator best-fit/coalesce, gradient checkpointing theo block, **data-parallel 2 rank + ZeRO-1 không NCCL** (`/dev/shm` + `cudaHostRegister`), **Muon** shard theo cả ma trận (`zero_cut=ns`). Đo trên **2× T4**: `world=2 opt=muon overlap=1 ring=8` = **3,91 kt/s**, 1 epoch trọn ≈ **10,4 h**, và **118/500 = 23,60 %** (in-range 118/118) ở 144,96 M token — **cùng điểm số với mốc của 2.1 trên cùng phần cứng**, lưu ý hai run đó **chưa cùng shape** (2.2 ở `V=65536`/191,08 M, đối chứng 2.1 ở `V221`/90,76 M; phép so cùng shape đã có số tốc độ trên 3060 — `+29…+37 % kt/s` — và là việc nối tiếp). 13 cổng test (gradcheck, parity vs 2.1, dpcheck, muon\_check, phases, lr\_schedule, vocab\_map…). **README đầy đủ: [`2.2/sow-math/README.md`](2.2/sow-math/README.md)**; log đo nguyên văn: [`2.2/sow-math/runs/`](2.2/sow-math/runs/); kế hoạch tăng throughput + nâng scale 4B–13B @ ctx 10240: **[`2.2/sow-math/PLAN.md`](2.2/sow-math/PLAN.md)** |
| **[`datasets/ultradata-datasets-report.md`](datasets/ultradata-datasets-report.md)** | nghiên cứu và phân loại 21 dataset của **UltraData** (OpenBMB / Tsinghua NLP) |

---

## 1. `sow-math` — LM số học, dense fp32

Model RWKV-style (`nn.Linear` dense, **không** ternary/BitNet) train trên `ADD_base_8M`: **vét hết**
mọi cặp (a,b) ∈ [−999,999]² × {+, −} = 7.992.002 bài, một template cố định, không dòng nào lặp.

| | |
|---|---|
| Model | L12 / D768 / V65536 = **191.084.544 param**, fp32 (764 MB) |
| Data | `ADD_base_8M.jsonl` 418.977.396 B, sha256 `8526b084…` → 145.479.034 token uint16 |
| Trainer | `sow_math_train.py` — kernel CUDA fp32 nhúng, chunked CE, AdamW fp32, resume theo `global_step` |
| Chạy | Kaggle P100 16 GB, `micro_bsz=12`, `grad_cp=False` — đo thật **14,82 GB**, **5,63 kt/s** |
| 1 epoch | 23.679 step / 145.483.776 token / **432,3 phút** (1 phiên) |

### Kết quả đo thật (cùng model + cùng data)

```
ADD_base_test (500 câu):  118/500 = 23,60%
  trong ±999:             118/118 = 100,00%
  ngoài ±999 (extrapolate): 0/382 =  0,00%
```

| độ dài toán hạng | exact-match | tỉ lệ trong data |
|---|---|---|
| 3 chữ số | **60/60 = 100,00%** | ~81% |
| 2 chữ số | 57/60 = 95,00% | ~9% |
| 1 chữ số | **44/60 = 73,33%** | ~1% ⇒ cặp 1-chữ-số ≈ 0,009% của 8M dòng |

**Đọc đúng:** model **học thuộc bảng**, không học thuật toán cộng — trong phạm vi đã thấy thì đúng
tuyệt đối, ngoài phạm vi thì sai tuyệt đối (kể cả `1494 + 9 = ?` → `34`). Và **vét hết không gian
không đồng nghĩa phủ đều**: số ngắn hiếm theo bình phương nên 1 chữ số chỉ đạt 73%. Ba hướng còn lại
đều là bài toán **data**, không phải model: oversample số ngắn, trải nhiều độ dài chữ số, và trộn
nhiễu khuôn (hiện 100% dòng dùng đúng một template nên model sập ngay khi khuôn lệch).

### Trần thật của 16 GB fp32 trên P100

AdamW fp32 giữ **16 byte/param** (weight 4 + grad 4 + 2 moment 4) nên số param bị chặn quanh
`(15 − 1,74) GB / 16 B ≈ 829M` **bất kể shape**. Chạm trần thì buộc phải `grad_cp=True`, và cái giá là
**~30 h/epoch = 4 phiên Kaggle** — gần trọn quota 30 h/tuần — đổi lấy **0 điểm** trên task này. Nên
mặc định vẫn là 191M; `python3 sow_math_train.py --plan True` in ra toàn bộ đường đánh đổi và không
cần GPU. Planner là fit bình phương nhỏ nhất trên **6 điểm đo thật** của P100, khớp lại cả 6 trong
±0,12 GB.

### Pipeline dataset

```bash
cd 2.0/sow-math
python3 sow_math_data.py download   # tải ADD_base_8M.jsonl canonical
python3 sow_math_data.py gen        # hoặc sinh lại y hệt generator gốc (đúng byte-for-byte, 27 s)
python3 sow_math_data.py tokenize   # jsonl -> data_pkg/math_add8m.bin (Rust, 4,5 s)
python3 sow_math_data.py verify     # sha256 + đếm dòng + tính lại a±b cả 7.992.002 dòng
python3 sow_math_data.py upload     # đẩy lên HuggingFace (private)
```

Dataset private: <https://huggingface.co/datasets/tritueviet/sow-math>

---

## 2. `2.1/sow-math` — ternary (b1.58) trên **bf16/fp32** + kernel fused RWKV-v7

> ⚠️ **2026-10-20: nhánh fp16 đã bị bỏ.** Dải số fp16 (exponent 5 bit) không chứa nổi residual stream
> của model (đi tới ~3e4 qua độ sâu) ⇒ forward lệch fp32 6–42 %/18–54 % ⇒ **cả 3 epoch fp16 đầy đủ đều
> 0/500**. 8 kernel fused đã **port sang bf16** (nguồn upstream vốn là bf16), trainer đổi tên thành
> `sow_math_train_fp32.py`, và có **dtype policy** `auto`/`bf16`/`fp32`. Lịch sử fp16 nằm trong git
> history + [`RUNS.md` §1–§12](2.1/sow-math/RUNS.md); [§13](2.1/sow-math/RUNS.md) là run T4 đã chạy
> xong, [§14](2.1/sow-math/RUNS.md) là bench + kết quả của nó.

Nhánh thứ ba của cùng thí nghiệm: **cùng model RWKV-7, cùng data `ADD_base_8M`, cùng harness**, nhưng
**đường compute chạy bf16 (hoặc fp32)**. Nhánh này nhắm **RTX 3060 (sm_86, có tensor core bf16)** và
**T4 (sm_75)**; P100 (sm_60) bị trainer từ chối rõ ràng.

**Master weight và optimizer vẫn fp32.** BitNet b1.58 có master gần 0 + gradient rất nhỏ; thu hẹp chúng
là bẫy “update nhỏ hơn 1 ulp biến mất” mà `sow-ternary/README.md` và `V3_TRACKING.md` đã ghi lại. Dtype
hẹp chỉ nằm ở **activation, operand GEMM, và kernel** — phần tăng tốc được, không phải phần lưu trữ.

**dtype policy (2 mode, không có `auto`):** `dtype="bf16"` (mặc định) → bf16 **chỉ khi card có tensor core
bf16 thật** (`bf16_native()` = compute capability ≥ 8); card không có (T4 sm_75, V100 sm_70) bị **in lý do
rồi ÉP về fp32**. `dtype="fp32"` → eager fp32. `fp16` và `auto` đều bị từ chối (`SystemExit`).
⚠️ Trainer **không hỏi `torch.cuda.is_bf16_supported()` nữa**: từ torch ~2.9 hàm đó tính cả bf16 **mô
phỏng** nên trả `True` trên sm_75 — đúng vì thế run T4 `sow-math-fp32-epoch1` gắn nhãn "fp32" lại train
bằng bf16 (`RUNS.md §14.2`). Hệ quả đã biết: trên T4 chỉ còn fp32 (**1,67 kt/s**, bsz 8, OOM ở bsz 12) và
**8 kernel fused không chạy được ở T4**; đường bf16 mô phỏng đo được 2,54–2,65 kt/s nhưng không còn được
chọn. fp16 từng là bản đầu của nhánh này và **đã nghỉ**: dải số 5 bit của nó không chứa nổi residual
stream của model (forward lệch fp32 6–42 %/18–54 %, cả 3 epoch fp16 đều kết ở 0/500).

**8 kernel fused bf16** vendored từ RWKV-v7 (`train_temp/cuda/`) — đúng bộ mà chính
`train_temp/README.md` gọi là đường nhanh nhất (`rwkv7_clampw_v3` + `*_bf16_v5` + `*_v1`). Upstream vốn
đã là bf16, nên bản ở đây gần như nguyên văn: `diff` (xem
[`kernels/README.md`](2.1/sow-math/kernels/README.md)) chỉ còn header + **4 khác biệt có chủ ý** — đáng
chú ý: `atomicAdd(float2*)` là **sm_90+** nên nguồn upstream **không build được cho T4/3060**.

### Đo thật — RTX 3060 12 GB (sm_86), L12/D768/V65536, ctx 512, corpus thật

| nhánh | `micro_bsz` | `grad_cp` | kt/s | peak VRAM |
|---|---|---|---|---|
| **bf16 fused** (`dtype=bf16`) | 12 | False | 8,90 | 9,14 GB |
| **bf16 fused** | **18** | False | **9,30–9,34** | 11,85 GB |
| bf16 fused | 12 | **True** | 7,16 | 4,01 GB |
| fp32 eager | 4 | False | **4,03** | 8,23 GB |
| fp32 eager | 16 | True | 3,68 | 5,43 GB |

Kaggle **T4 16 GB**: fp32 **1,67 kt/s** (bsz 8; bsz 12 OOM) — đây là mode **duy nhất** T4 còn dùng được,
vì `dtype=bf16` bị ép về fp32 ở đó. (Đường bf16 mô phỏng trước khi bỏ `auto` đo được 2,54–2,65 kt/s, tức
bỏ nó tốn **+59 %** thời gian trên T4 — ghi lại để đọc khi cần.) Bảng đầy đủ (mọi tổ hợp bsz × `grad_cp` ×
`ce_chunk`, cả hai card, kèm **tham số khuyến nghị theo từng card**):
[`2.1/sow-math/BENCH.md`](2.1/sow-math/BENCH.md).

“Toán không đổi” được kiểm bằng **so tensor chứ không bằng đường loss**: `test_sow_math_fp32.py`
**44/44 PASS** (§0 kiểm chính sách dtype, §7 chạy fused vs eager cùng trọng số/batch, 3 batch ⇒ loss lệch
**2,2e-4**, grad từng tham số lệch tối đa **3,6 %**).

```bash
cd 2.1/sow-math
python3 sow_math_train_fp32.py --plan True        # bảng ngân sách VRAM + dtype đã resolve
python3 test_sow_math_fp32.py                     # test đối chiếu (44 test)
python3 sow_math_train_fp32.py --smoke True --smoke_steps 30 --micro_bsz 12 --resume none --out_dir ./out_smoke
```

Số đo đầy đủ + hạn chế + việc tiếp theo: [`FP32_TRACKING.md`](2.1/sow-math/FP32_TRACKING.md); lịch sử
chạy (kể cả phần fp16 đã nghỉ) ở [`RUNS.md`](2.1/sow-math/RUNS.md). **Run T4 1 epoch
([`sow-math-fp32-epoch1`](https://www.kaggle.com/code/tritueviet/sow-math-fp32-epoch1)) đã complete
phiên 1** — 65,36 M token (44,9 % epoch), 1,61 kt/s, loss 0,903, chấm được **103/500 = 20,60 %**, trong
đó **103/118 = 87,29 % in-range** (§14 `RUNS.md`). Lưu ý log in ra `resolved bf16 (bf16_supported=True,
sm_75)`: phiên này đã chạy **bf16**, không phải fp32 như tên preset.

**Lịch sử chạy thật** (A/B 3 nhánh, bench theo bsz, run `lr=6e-4` phân kỳ ở ~10M token, run `lr=2e-4`
sạch 2.167 bước/13,3M token, kết quả test, bench + kết quả T4):
[`2.1/sow-math/RUNS.md`](2.1/sow-math/RUNS.md). Số đo trên data thật (3060, bf16 fused): **9,34 kt/s /
11,85 GB** ở bsz 18 ⇒ 1 epoch ≈ **4,3 h** (T4 fp32 theo policy mới: 1,67 kt/s ⇒ ~24 h = 3 phiên).

**Kết quả chốt (2026-10-22): 1 epoch trên 2×T4, `--bitnet` được 118/500 = 23,60 %, in-range 118/118 =
100 %** — trùng khớp tham chiếu dense fp32 `2.0/sow-math` và ternary fp32 `sow-ternary` (loss 0,8859 so
với 0,885), trong khi **cả 3 epoch fp16 đều 0/500**. Run
[`thongminhyeunu/sow-math-fp32-2gpu`](https://www.kaggle.com/code/thongminhyeunu/sow-math-fp32-2gpu):
`nproc=2 · per-GPU bsz 8 · fp32` ⇒ **4,34 kt/s, 9,32 h/epoch, 1 phiên** (2,6× của 1 GPU). Chi tiết:
[`RUNS.md §17`](2.1/sow-math/RUNS.md).

---

## 3. Tokenizer Rust — fork `json2bin`

[`json2bin/`](json2bin/) là bản vendored + patch của
[cahya-wirawan/json2bin](https://github.com/cahya-wirawan/json2bin) v0.3.0 (Apache-2.0), dùng thay cho
`sow_math_prepare.py` khi cần nhanh.

| | `sow_math_prepare.py` (15 tiến trình) | json2bin (Rust, 8 thread) |
|---|---|---|
| 7.992.002 document | 41,5 s | **0,93 s** (không shuffle) / **4,5 s** (shuffle) |
| Kết quả | 290.958.068 B | **byte-identical** với Python khi `--shuffle-seed 0` |

Thêm 4 thứ (`--vocab`, `--doc-suffix`, `--shuffle-seed`, sửa `--output-dir`) và sửa **2 bug thật của
upstream** — đáng chú ý nhất là mỗi thread luôn vứt bỏ dòng nó đáp xuống, nên khi ranh giới thread rơi
đúng vào đầu dòng thì **mất im lặng 1 document** (repro: 8 dòng × 32 byte, `-t 4` chỉ giữ 5/8). Chi
tiết + cách kiểm chứng trong [`json2bin/README.md`](json2bin/README.md).

---

## 4. UltraData Dataset Research

Nghiên cứu và phân loại bộ dataset của nền tảng **UltraData** (OpenBMB / Tsinghua NLP), kèm hướng dẫn
chọn dữ liệu cho từng giai đoạn huấn luyện LLM (pre-training → SFT → RL).

- Báo cáo đầy đủ: [`datasets/ultradata-datasets-report.md`](datasets/ultradata-datasets-report.md)
  - Tổng quan khung phân tầng dữ liệu **L0–L4**.
  - Phân loại **21 dataset** theo mục đích train.
  - Bảng tổng hợp (cấp L, quy mô, license, link HuggingFace).
  - Hướng dẫn chọn **pre-training thường vs. pre-training tổng hợp L3**.
  - **Recipe dataset cho model ~2B** (kiểu MiniCPM5-2B) theo 5 giai đoạn.

| Nhóm | Dataset tiêu biểu |
|:---|:---|
| Pre-training (L1/L2) | Ultra-FineWeb, Ultra-FineWeb-L1, DCAD-2000, UltraData-Math-L1/L2, UltraData-Code |
| Pre-training tổng hợp (L3) | Ultra-FineWeb-L3, UltraData-Math-L3 |
| SFT | UltraData-SFT-2605, UltraData-SFT-Agent-2609, UltraChat, UltraInteract_sft |
| Preference / DPO | UltraFeedback, UltraInteract_pair |
| RL / RLVR | UltraData-RL-2609 |
| Knowledge graph / L4 | FactNet |

Nguồn: trang gốc <https://ultradata.openbmb.cn/datasets> · API `POST https://ultradata.openbmb.cn/api/dataset/list` ·
khung L0–L4: arXiv:2602.09003

---

## 5. `sow-math-c` — trainer C/CUDA (13B trên 1×T4 16 GB)

Bản viết lại **không PyTorch** của cùng model RWKV-7, để vượt trần `elementwise` của eager PyTorch
(~20.000 kernel/step ⇒ fp16 chỉ được 1,5×, xem `2.0/sow-math/V3_TRACKING.md`). Cùng cơ chế lưu trữ với
v3: **master int8 per-row** + **forward b1.58 ternary** cho 6 ma trận backbone + **Adafactor factored**
+ **stochastic rounding**.

| | |
|---|---|
| Đã viết | `include/{sow.h,kernels.h}`, `src/{config,rng,util,plan,model,forward,data,main}.c`, `src/cuda/{common,quant,init,gemm,elementwise,recurrence,ce,adafactor,selftest}.cu` — 3.617 dòng |
| Build | `make` (gcc cho `.c`, nvcc cho `.cu`) → `build/sow_math_c`; `make plan` chạy được **không cần GPU** |
| Selftest | **28/28 PASS** — 4 tổ hợp orientation × 3 dtype; int8×int8→int32 khớp tuyệt đối |
| M2 forward | `ln 65536` = 11,0904 · **sow-math-c 11,0938** · v1/v3 PyTorch 11,2362 |
| M3 optimizer | Adafactor + SR khớp host double tới **4,2e-07**; sub-LSB update: round tất định mất sạch, SR giữ được |
| Chưa có | **backward** (`src/backward.c`) ⇒ loss còn đứng yên. 13B cũng chưa chạy thật |

`--mode plan` 13B (L38/D5120/V65536, ctx 512): **12,96B param**, resident **14,66 GB**, peak dự
**15,63 GB** ⇒ vừa 16 GB.

---

## Cấu trúc repo

```
sow-v2.0/
├── README.md                          # file này
├── datasets/
│   └── ultradata-datasets-report.md   # báo cáo UltraData
├── json2bin/                          # tokenizer Rust (fork, Apache-2.0)
│   ├── Cargo.toml  Cargo.lock  LICENSE.txt
│   ├── README.md                      # 4 patch + 2 bug đã sửa + cách kiểm chứng
│   └── src/main.rs
├── 2.1/                               # phiên bản 2.1
│   └── sow-math/                    # ternary b1.58 trên bf16/fp32 + 8 kernel fused RWKV-v7
│       ├── README.md                # tài liệu đầy đủ của sow-math 2.1
│       ├── FP32_TRACKING.md         # số đo thật, bug đã bắt, hạn chế, việc tiếp theo
│       ├── RUNS.md                  # lịch sử chạy; §13 = run T4 fp32 + cách lấy output
│       ├── runs/                    # train_log.csv / log kernel gốc của từng run
│       ├── sow_math_train_fp32.py   # trainer 1-file (dtype policy + nhúng 8 kernel + quantizer)
│       ├── sow_math_fp32_quant.py   # BitLinear/quantizer bản chuẩn
│       ├── test_sow_math_fp32.py    # test đối chiếu từng phần (44 test)
│       ├── kernels/                 # 8 kernel bf16 (.cu/.cpp) + README map upstream
│       ├── cuda/                    # kernel recurrence fp32 (đường tham chiếu)
│       ├── viz/dataflow.html        # sơ đồ disk→RAM→CPU→VRAM→GPU
│       └── tokenizer/ eval_data/ scripts/ data_pkg/
└── 2.0/                               # phiên bản 2.0
    ├── sow-math/                      # trainer PyTorch fp32 + pipeline dataset
    │   ├── README.md                  # tài liệu đầy đủ của sow-math
    │   ├── V3_TRACKING.md             # log v3 + sow-math-c (cơ chế, số đo, bug, việc tiếp theo)
    │   ├── sow_math_train.py          # trainer + planner ngân sách VRAM
    │   ├── sow_math_train_v3.py       # v3: int8 master + ternary forward + Adafactor
    │   ├── sow_math_data.py           # gen / download / tokenize / verify / upload
    │   ├── sow_math_prepare.py        # jsonl -> .bin (đường Python)
    │   ├── sow_math_{infer,chat,eval,quant,packed_io}.py
    │   ├── tokenizer/                 # TRIE tokenizer + vocab 65536 (vendored)
    │   ├── cuda/                      # kernel WKV fp32
    │   ├── scripts/                   # push Kaggle / kg / upload dataset
    │   └── data_pkg/ eval_data/       # corpus đã tokenize + test set
    └── sow-math-c/                    # trainer C/CUDA, không PyTorch
        ├── include/{sow.h,kernels.h}
        ├── src/{config,rng,util,plan,model,forward,data,main}.c
        ├── src/cuda/*.cu              # gemm / quant / elementwise / recurrence / ce / adafactor
        └── Makefile                   # make | plan | init | smoke | clean
```

## Weights & Biases

Trainer log lên wandb khi có key — CFG `wandb_key` trong `2.0/sow-math/sow_math_train.py`
(hoặc biến môi trường `WANDB_API_KEY`). `wandb` được pip cài on-demand nếu thiếu.
Bench cũng log (`bench/kt_s`, `bench/step_ms`, `bench/peak_vram_gb`, ...), không chỉ train.

| | |
|---|---|
| Project | `sow-math-p100` |
| Entity | `tuongvv-it-tritueviet` |
| API key | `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` |

```bash
# local
WANDB_API_KEY=<key> python3 2.0/sow-math/sow_math_train.py --smoke True --smoke_steps 15 \
    --micro_bsz 4 --grad_cp True --optimizer muon --resume none --data_file data_pkg/math_add8m.bin

# Kaggle (push_kernel.py bơm key vào CFG của script kernel)
python3 2.0/sow-math/scripts/push_kernel.py --account 1 --slug sow-math-muon \
    --dataset tritueviet/sow-math-add8m-data \
    smoke=False micro_bsz=12 exit_tokens=145479034 optimizer=muon wandb_key=<key>
```

> **Cảnh báo:** key này là credential sống và đang nằm trong file được git track. Repo
> hiện **private** nên chưa lộ; nếu đổi sang public (hoặc push history ra ngoài) thì phải
> rotate key trên <https://wandb.ai/authorize>. Muốn an toàn hơn thì để nó ở file
> gitignore (`wandb/` đã ignore sẵn) và dùng `WANDB_API_KEY` thay vì CFG.

## Môi trường

- Train: Kaggle **P100 16 GB** (sm_60, fp32; không bf16, fp16 vô dụng vì không có tensor core).
- Tokenize: `cargo build --release` trong `json2bin` (Rust 1.90 đã test).
- Dataset: Python 3.10 + `numpy`; upload cần `huggingface_hub` và `HF_TOKEN`.
