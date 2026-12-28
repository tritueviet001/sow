# `runs/` — log train gốc

Mỗi file `.csv` là `train_log.csv` do `sow_math_train_fp32.py` ghi:
`step,loss,lr,kt_s,tokens,vram_gb,elapsed_min` (loss là EMA 0,95; token là số uint16, không phải doc).
Các file `.txt`/`.log` là log nguyên văn hoặc log chấm điểm.

| file | cấu hình | kết quả |
|---|---|---|
| `local-3060-bsz4-fp16-eager.csv` | RTX 3060, bsz 4, ctx 512, fp16, **eager** | 6,56 kt/s · 6,7 GB · loss 11,2444 → 5,396 @30 |
| `local-3060-bsz4-fp16-fused.csv` | RTX 3060, bsz 4, ctx 512, fp16, **fused** | **8,08 kt/s** · **5,3 GB** · loss 11,2444 → 5,384 @30 |
| `local-3060-bsz12-lr6e-4-diverged.csv` | RTX 3060, bsz 12, lr **6e-4** | loss 1,29 → **NaN ở ~10,0 M token** (phân kỳ) |
| `local-3060-bsz12-lr2e-4.csv` | RTX 3060, bsz 12, lr **2e-4** | 10,45 kt/s · 8,57 GB · loss 11,2411 → **1,2947** sau 2.167 bước / 13,31 M token |
| `kaggle-ep1-skip-diagnosis.txt` | load checkpoint Kaggle + hook từng module | chỉ ra tensor đầu tiên non-finite: `blocks.10.ln2`, sau khi `relu(k)²` của cmix đạt **11.530** |
| `kaggle-ep1-eval-bitnet.txt` | chấm test checkpoint Kaggle, `--bitnet` | **0/500**, `pred=''` |
| `kaggle-ep1-eval-fp32.txt` | chấm test, `--fp32-eval` | **0/40**, `pred='- - - - …'` |
| `kaggle-ep1-train.log` | log train nguyên văn run epoch1 (Kaggle T4) | 23.679 bước nhưng **14.100 skip**, loss đứng ở 2,055 |
| `kaggle-ep1b-train-log.csv` | `train_log.csv` của run epoch1b (T4, `act`/`y` fp32) | **0 skip** · 5,82 kt/s · loss 11,2411 → 1,22 (3 M) → **2,27** cuối |
| `kaggle-ep1b-eval.txt` | chấm test checkpoint epoch1b trên Kaggle | **0/500** ở cả `--bitnet` lẫn `--fp32-eval` — xem `../RUNS.md` §8 |
| `kaggle-ep1c-eval.txt` | chấm test checkpoint epoch1c (`residual_fp32`) | **0/500** (loss cuối 1,889 so với 2,27 của epoch1b) — xem `../RUNS.md` §11 |
| `kaggle-bf16-ep1-eval-bitnet.txt` | chấm **`sow-math-fp32-epoch1`** (T4, thực chất **bf16**), `--bitnet` | **103/500 = 20,60 %** · in-range **103/118 = 87,29 %** — xem `../RUNS.md` §14, `../BENCH.md` §3 |
| `kaggle-bf16-ep1-eval-bitnet.json`, `…-fp32.json` | kết quả **từng câu** của hai lần chấm trên | `--fp32-eval`: 0/500 (QAT: master thô không phải model) |
| `kaggle-gpu-check.txt` | kernel `sow-math-gpu-check` (account 3): `device_count`, tên/VRAM từng GPU, `is_bf16_supported()` vs `bf16_native()` | **`device_count = 2`** — một session T4 là **2× T4 15,6 GB**; `is_bf16_supported()=True` nhưng `bf16_native()=False` ⇒ bf16 mô phỏng — xem `../RUNS.md` §14.6 |
| `kaggle-fp32-2gpu-train-log.csv` | run **1 epoch trọn** trên **2 GPU** (`nproc=2`, per-GPU bsz 8, fp32) | 17.759 bước · 145,48 M token · **559,4 min** · **avg 4,34 kt/s** · 11,87 GB/GPU · loss 11,2465 → **0,8859** |
| `kaggle-fp32-2gpu-eval-bitnet.txt` | chấm checkpoint 1 epoch đó, `--bitnet` + `--fp32-eval` | **118/500 = 23,60 %** · in-range **118/118 = 100 %** · ngoài ±999 0/382 — trùng khớp tham chiếu dense fp32; xem `../RUNS.md` §17.4 |
| **`bench-2xt4-grid.csv`** | **toàn bộ 87 điểm bench đo thật** trên 2×T4, trích **nguyên văn** từ 6 log dưới (script `scripts/`-side, không gõ tay) | `corpus,params,grad_cp,zero_opt,micro_bsz,tokens_per_step,kt_s,ms_per_step,peak_vram_gb,status`; 70 điểm V221 + 17 V65536, trong đó 6 dòng `status=OOM`. Cột `flag=outlier` đánh dấu điểm `V65536·gc0·zo0·bsz8` (2,58 kt/s) mà chính `RUNS.md §17.4` đo cùng cấu hình ra 4,34 kt/s |
| `kaggle-v221-bench-2gpu.log` | kernel bench, T4×2, **V221** (`map compact 65536 -> 221`, 90.760.704 param), fp32, `bench_bsz=10,12,14,16` × `grad_cp` × `zero_opt` | bsz 12 = 7,84 kt/s · **12,02 GB**; bsz 16 **OOM**; `zero_opt` −0,36 GB ở mọi điểm |
| `kaggle-v221-small-bsz-2gpu.log` | như trên, `bench_bsz=6,8,10,12` | bsz 6 & 8 = **7,57 kt/s** · 6,78 / 8,53 GB |
| `kaggle-v221-large-bsz-2gpu.log` | như trên, `bench_bsz=14,16,20,24,32` | bsz 14 = **8,43 kt/s · 13,76 GB**; bsz 16 OOM; `grad_cp=1` chạy tới bsz 32 nhưng vẫn 5,92 kt/s · 4,88 GB |
| `kaggle-v221-bsz4-2gpu.log` | như trên, `bench_bsz=4,6,8` | bsz 4 = 6,44 kt/s · 5,04 GB |
| `kaggle-v221-bsz1-2gpu.log` | như trên, `bench_bsz=1,2,3` | bsz 1 = **4,26 kt/s · 2,44 GB** (thấp nhất dải) |
| `kaggle-v65536-bench-2gpu.log` | như trên nhưng corpus qua `--dataset` (**không** kèm `vocab_map.npz` ⇒ **V65536**, 191.084.544 param), `bench_bsz=8,10,12,13,14` | bsz 12 **OOM** khi `zero_opt=0`; chạy **14,29 GB** khi `zero_opt=1`; bsz 13 OOM |

`bench-2xt4-grid.csv` là bản gốc của mọi bảng ở [`../BENCH.md`](../BENCH.md) §2c–2d. Hai tính chất
**kiểm chứng được** từ nó: **peak VRAM tái lập tuyệt đối** giữa các session (cùng `bsz` ⇒ đúng cùng số),
còn **kt/s lệch 9,6–17,3 %** ở *cùng* config giữa các session ⇒ chỉ so được kt/s **trong cùng một run**.
Mọi điểm đều ở **`ctx_len=512`** — chưa có run nào quét ctx.

Bối cảnh + cách đọc từng con số: [`../RUNS.md`](../RUNS.md). Số đo tốc độ theo tham số:
[`../BENCH.md`](../BENCH.md). Cơ chế và bug đã bắt: [`../FP32_TRACKING.md`](../FP32_TRACKING.md).
