# sow-math — experiment tracking

Nhật ký các lần đo/train. Mỗi lần ghi: cấu hình, GPU, kết quả (kt/s, peak VRAM, thời gian),
link Kaggle + wandb. Số nào chưa đo được thì ghi rõ.

## TL;DR

Port **Muon** (từ [nil0x9/flash-muon](https://github.com/nil0x9/flash-muon)) vào `sow_math_train.py`
để thay AdamW cho các weight 2D của att/ffn. Kết luận sau khi đo: **trên fp32 không tensor-core
(T4/P100) Muon là bước lùi về throughput (−22…−31%), chỉ được ~0,34 GB bộ nhớ.** Ưu thế của
flash-muon đến từ bf16/tensor core + `all_gather` đa GPU, không phải fp32 đơn lẻ.

⚠️ **Kaggle không cấp P100 cho account này** — ép `machineShape=NvidiaTeslaP100` vẫn nhận
**Tesla T4 (sm_75)**; đã kiểm chứng bằng probe kernel (`tritueviet/gpu-probe-p100`, log:
`PROBE GPU: Tesla T4 cap: (7, 5)`). Mọi số dưới đây là **T4**, không phải P100.

## Cấu hình chung

| | |
|---|---|
| Model | L12 / D768 / V65536 = 191.084.544 param, fp32 |
| Data | `math_add8m.bin` — 145.479.034 token (data THẬT, mount từ Kaggle Dataset) |
| Muon set | 84.934.656 param (att/ffn `*.weight`, 2D). emb/head (100,6M) + 1D vẫn AdamW |
| Muon state | 1 momentum buffer (4 B/param) vs AdamW 2 moment (8 B/param) ⇒ ~0,34 GB tiết kiệm |
| NS | fp32, 5 bước (P100/T4 không có bf16 tensor core) |

## E1 — local RTX 3060, bench cả 2 optimizer

`grad_cp=True`, `bench_steps=5`, data thật.

| optim | bsz | kt/s | peak VRAM |
|---|---|---|---|
| adamw | 4 | 3,85 | 4,56 GB |
| adamw | 8 | 4,18 | 4,89 GB |
| muon | 4 | 2,51 | 4,23 GB |
| muon | 8 | 3,24 | 4,55 GB |

Muon vs adamw: **−34,7%** kt/s @bsz4, **−22,5%** @bsz8, **−0,34 GB** peak.

## E2 — Kaggle T4 (không pin GPU), 2 account song song

`grad_cp=0`, `bench_bsz=8,10,12,13,14`, `bench_optim=adamw,muon`, `bench_steps=20`, data thật.

| optim | bsz | acct1 kt/s / GB | acct2 kt/s / GB |
|---|---|---|---|
| adamw | 8 | 2,93 / 11,44 | 3,13 / 11,44 |
| adamw | 10 | 2,81 / 13,41 | 3,11 / 13,41 |
| adamw | 12 | **OOM** | **OOM** |
| muon | 8 | 2,08 / 11,08 | 2,19 / 11,08 |
| muon | 10 | 2,20 / 13,09 | 2,38 / 13,09 |
| muon | 12 | 2,27 / 14,44 | 2,43 / 14,44 |
| muon | 13 | **OOM** | **OOM** |

`muon vs adamw`: acct1 −29,1% @8, −21,6% @10, −0,36/−0,32 GB · acct2 −29,9% @8, −23,4% @10.

Cần chú ý: **adamw OOM ở bsz12 trên T4** dù planner dự đoán 14,94 GB < 16 GB — default tuned
cho P100 không chuyển thẳng sang T4.

- <https://www.kaggle.com/code/tritueviet/sow-math-ab-opt-a>
- <https://www.kaggle.com/code/vudieulinh001/sow-math-ab-opt-b>

## E3 — Kaggle, pin `machineShape=NvidiaTeslaP100` → vẫn T4

Lặp lại E2 với `--machine-shape NvidiaTeslaP100`. Kết quả **trùng khớp** (VRAM y hệt), xác nhận
deterministic + pin bị bỏ qua:

| optim | bsz | acct1 kt/s / GB | acct2 kt/s / GB |
|---|---|---|---|
| adamw | 8 | 3,02 / 11,44 | 2,91 / 11,44 |
| adamw | 10 | 2,96 / 13,41 | 2,75 / 13,41 |
| adamw | 12 | OOM | OOM |
| muon | 8 | 2,07 / 11,08 | 2,05 / 11,08 |
| muon | 10 | 2,27 / 13,09 | 2,18 / 13,09 |
| muon | 12 | 2,33 / 14,44 | 2,23 / 14,44 |
| muon | 13 | OOM | OOM |

- <https://www.kaggle.com/code/tritueviet/sow-math-ab-p100-a>
- <https://www.kaggle.com/code/vudieulinh001/sow-math-ab-p100-b>

## E4 — Kaggle train thật (data thật), 2 account song song

`smoke=True smoke_steps=300 micro_bsz=10 warmup_steps=50 resume=none`, data thật, wandb on,
cùng `micro_bsz=10` để A/B công bằng (muon còn dư địa lên 12 — xem E2/E3). Smoke không lưu
checkpoint nên chỉ có loss, không có weights để eval exact-match.

| job | optim | loss@20 | loss@100 | loss@200 | loss@300 | kt/s | peak VRAM | 300 step |
|---|---|---|---|---|---|---|---|---|
| `tritueviet/sow-math-real-adamw` | adamw | 6,4048 | 1,4373 | 1,2733 | **1,2222** | **2,76** | 13,44 GB | **9,3 min** |
| `vudieulinh001/sow-math-real-muon` | muon | 6,5498 | 1,3795 | 1,1935 | **1,1618** | 1,95 | 13,13 GB | 13,0 min |

First loss **11,2436** giống nhau ở cả hai (cùng init), cùng 1.536.000 token, cả hai
`LOSS DECREASING: OK`. Muon: **−29% kt/s**, **−0,31 GB**, **+40% wall time** cho cùng số step.
Loss cuối của muon thấp hơn chẵn chút nhưng **không so trực tiếp được** — nhóm Muon chạy lr
riêng (`muon_lr=0.02`), đây không phải so sánh lr-matched.

Planner đối chiếu: adamw đo 13,44 GB (dự 13,25), muon đo 13,13 GB (dự 13,25) — lệch ≤0,2 GB.

- <https://www.kaggle.com/code/tritueviet/sow-math-real-adamw>
- <https://www.kaggle.com/code/vudieulinh001/sow-math-real-muon>

## E5 — v2 (Adafactor + grad_accum): trần model trên cùng 16GB

`sow_math_train2.py`, Kaggle T4, data thật, `ctx=2048`, `micro_bsz=1`, `grad_cp=True`,
`bench_steps=8`. Planner v2 lấy bytes/param làm tham số: adamw 16 / adafactor β1=0.9 12 /
adafactor β1=0 8.

| optimizer | shape | params | kt/s | peak VRAM |
|---|---|---|---|---|
| adamw | D1024/L16 | 347M | 1,23 | 6,92 GB |
| adamw | D1536/L20 | 796M | — | **OOM** |
| adamw | D2048/L20 | 1320M | — | **OOM** |
| adafactor | D1024/L16 | 347M | 1,06 (−14,3%) | 4,31 GB (−2,62) |
| adafactor | D1536/L20 | 796M | 0,45 | 8,21 GB |
| adafactor | **D2048/L20** | **1320M** | 0,30 | **12,61 GB** |

⇒ Cùng thẻ 16GB: trần của v1/AdamW là **347M** (796M đã OOM); v2/Adafactor chạm **1.320M = 3,8×**
(planner dự 12,75 GB, đo 12,61 GB). Adafactor chậm hơn adamw ~14% trên cùng shape.

- <https://www.kaggle.com/code/tritueviet/sow-math-v2-bench>

## E6 — v2 train thật 1,32B trên T4: FIT được nhưng PHÂN KỲ

`n_layer=20 n_embd=2048 ctx_len=4096 micro_bsz=1 grad_accum=2 lr_init=6e-4 warmup_steps=10
optimizer=adafactor adafactor_beta1=0`, 30 step, data thật.

```
first loss 11,1878 → step10 9,7952 → step20 12,7000 → step30 14,1147   LOSS DECREASING: FAIL
vram 14,66 GB (planner dự 13,19 → +1,47 GB: CUDA context T4 khác P100)
0,33 kt/s, 12,4 min cho 30 step = 245.760 token
```

⇒ **v2 fit và chạy được 1,32B** (điều v1 không làm được), nhưng `lr=6e-4` quá cao cho model 1,32B và
β1=0 không có momentum để giảm dao động → loss bật lên sau khi giảm. Đây là lỗi **hyperparameter**,
không phải bộ nhớ: cần hạ lr (~1e-4) và/hoặc bật `adafactor_beta1=0.9` (tốn +4 B/param).

- <https://www.kaggle.com/code/vudieulinh001/sow-math-v2-train>

## E7 — v2 + Muon (`optimizer="muon_adafactor"`: Muon cho weight 2D, Adafactor cho phần còn lại)

Muon chỉ thay được AdamW (8 B/param state → 4), nhưng v2 đã dùng Adafactor (~0,1 B/param), nên Muon
là **bước lùi 40× về state** ở phần nó phụ trách (~71-76% param ở các shape lớn).

Local RTX 3060, D1536/L20 (796M), ctx 2048, B=1:

| optimizer | kt/s | peak VRAM |
|---|---|---|
| adamw | — | OOM |
| **adafactor β1=0** | **0,90** | **8,22 GB** |
| adafactor β1=0,9 | — | OOM |
| muon (AdamW cho phần còn lại) | — | OOM |
| muon_adafactor | 0,37 | 10,50 GB |

Hai lý do Muon không hợp v2:
1. **Bộ nhớ**: momentum 4 B/param × 71-76% param ⇒ +2,3 GB ở 796M; ở 1,32B thành ~14,5 GB state
   ⇒ đẩy cấu hình vượt ngân sách 16 GB mà adafactor một mình vừa đủ.
2. **Tốc độ tệ dần theo width**: NS trong Muon tốn ~O(C³) còn training ~O(C²), nên overhead tương đối
   tăng theo C — đo được **−25% ở C=768** (191M) và **−59% ở C=1536** (796M).

Kaggle T4 (2 shape × 4 optimizer, data thật): <https://www.kaggle.com/code/tritueviet/sow-math-v2-muon>
— job còn đang chạy lúc dừng, lấy kết quả sau bằng
`python3 scripts/kg.py --account 1 output tritueviet/sow-math-v2-muon -o kernel_out_v2_muon`.

## wandb

Project `sow-math-p100`, entity `tuongvv-it-tritueviet`: <https://wandb.ai/tuongvv-it-tritueviet/sow-math-p100>.
Bench log `bench/kt_s`, `bench/step_ms`, `bench/peak_vram_gb`, `bench/tokens_per_step`,
`bench/optimizer`, `bench/micro_bsz`; train log `loss`, `lr`, `kt/s`, `Mtokens`. Key nằm ở README root.

## Suy ra thời gian epoch trên T4 (145,48M token)

| | kt/s | h/epoch |
|---|---|---|
| adamw bsz8 | 2,95 | 13,7 |
| adamw bsz10 | 2,84 | 14,2 |
| muon bsz12 | 2,28 | 17,7 |

Không cấu hình Muon nào thắng được AdamW về thời gian, kể cả khi dùng hết phần bộ nhớ tiết kiệm.
