# plan2 — review engine và kế hoạch train 13B trên 2× T4 / P100

Ngày: 07/11. Nhánh: `2.2/sow-math-t4-leg8`. Tài liệu này là kết quả review source `src/`
và tổng hợp số liệu từ `PLAN.md` §11–§12, `README.md`, `runs/README.md` và các log leg 8
(`kaggle-scale16-t4.log`, `kaggle-dp-p3-t4.log`, `kaggle-scale-over-t4.log`).

---

## 1. Hiện trạng — số đã đo trên T4

- **Engine**: RWKV-7 + BitNet ternary (`src/model.h:1-25`), **fp32-eager 100%** — chủ ý cho
  T4 `sm=75` không có bf16 tensor core (`src/core.h:2-7`). int8 chỉ là **lưu trữ** master
  weight (1B code + scale fp32/row, `core.h:44-54`, `ops.cu:246-308`); mọi FLOP vẫn là
  cuBLAS SGEMM (`core.h:117`, `ops.cu:110-140`).
- **13B = L48/C4736/V221 = 13,29B param**. T4 usable = **14,56 GiB/rank**.
- **Model lớn nhất đã train thật trên một T4** (leg 8 `scale=1`): **2,526B**
  (L48/D2048, int8+Adafactor, peak 13,35 GB, 0,15 kt/s). Tại ctx 10240 trần chỉ
  ~0,98–1,4B (fp32 Muon 982,8M → peak 12,37 GB; int8+Adaf 1,408B → peak 8,31 GB).
- **Thang §12.1** (GiB/rank, ctx 10240): S0 fp32+Muon = **148,9** → S1 offload = 140,4 →
  S2 per-op ckpt = 131,8 → S3 int8+grad-stream+Adafactor = **20,8** → S4 weight-shard×2 =
  **14,1 (vẫn vượt trần)** → **S4b (α=20) = 12,2 ← ô mục tiêu**; S4c (boundary fp16) =
  11,9 nhưng chỉ tại ctx 4096. Δ từng đòn: int8 −36,1; **grad stream −49,5 (lớn nhất)**;
  Adafactor −25,4; offload −8,5; per-op ckpt −8,6; weight-shard −6,7.
- Ba thành phần quyết định S4 **chưa có trong code**, mới là knob plan:
  `weight_shards` (`train.cu:137-139`), per-op ckpt P2b (`train.cu:606`), grad stream ở
  world=2 (2b-ii — đang `exit(2)`, vì mailbox ZeRO-1 chính là buffer mà 2b-i xoá).
- **Tường thời gian §12.3**: 13B @ ctx 10240 = **1097 s/bước fp32** → epoch = 30 ngày.
  Deliverable chốt trong PLAN: **1.000 bước ≈ 61,4M token ≈ 2,9 ngày fp16 ≈ 6 phiên
  Kaggle nối nhau** — nhưng **đường fp16 cũng chưa có trong engine**.
- **G3 chưa đóng** (gate duy nhất có thể giết §12): int8+SR+Adafactor phải đạt
  **≥113/500** tại 191M token; cần hai phiên ~11h. Rủi ro resume đã loại
  (`kaggle-g3-rehearse-t4.log`, drift 0,4× floor).
- Đã tốt, không đụng: ZeRO-1 qua `/dev/shm` không cần NCCL (đúng ràng buộc T4 không
  NVLink, `ddp.h:1-41`), `zero_cut=ns` (+8,7%), `overlap ring=8` (+4,2%),
  `data_warm=1` (+40%), `vocab_map=auto` (+34%).

## 2. Còn tối ưu được không — CÓ, bốn nhóm theo thứ tự ưu tiên

### A. Compute (quyết định tường thời gian 13B)

1. **Ternary GEMM thật thay vì materialize Weff.** `ternary_linear` (`ops.cu:395-413`)
   copy fp32 đầy đủ 12C² float mỗi lần gọi (~1,08 GB/block tại C=4736) rồi mới SGEMM.
   Đòn đơn lẻ lớn nhất cho **cả tốc độ lẫn bộ nhớ**: viết GEMM int8-code × act-quantized
   dùng **IMMA/dp4a trên T4** (130 TOPS INT8 so 8,1 TFLOPS FP32). Hiện int8 là
   *storage-only*.
2. **Đường fp16** (boundary + activation, accumulate fp32, loss-scale): T4 fp16 tensor
   core 65 TFLOPS. PLAN đã định giá 30 ngày → 6,9 ngày/epoch; code chưa có gì.
3. **WKV-7 backward spill**: 255 reg + spill → 4 block/SM, occupancy 3,7% (deploy) /
   ~11,5% (13B) (`wkv7.h:22-24`, `Makefile:8-9`, log G0). Cần bản chunked như
   `cuda.py` của RWKV; block 64-thread đang chặn occupancy.
4. **Fusion elementwise**: time_shift + sigmoid/tanh/softplus + mul_vec đang là các
   kernel rời, round-trip full (`model.cu:273-296`) — dễ làm, vài phần trăm.

### B. Memory (quyết định 13B có vừa hay không)

5. **P2b — per-op replay, α 77,7 → 30.** Tiên quyết cho ctx 10240; giá +30–40% GEMM.
   Lưu ý §12.7: α=30 là *mục tiêu kỹ thuật, chưa từng đo*.
6. **2b-ii — grad_stream tại accum>1 / world=2 / có clip.** −49,5 GiB/rank ở 13B, đòn
   lớn nhất thang; hiện `exit(2)` (`model.h:39-45`). Hướng giải quyết clip: two-pass
   (tính scale trước) hoặc clip per-slice.
7. **P4 — weight_shards=2 (kiểu FSDP).** −6,7 GiB/rank: chia đôi int8 code + row scale,
   all-gather theo block qua shm.
8. **Optimizer CPU offload** (`[missing]`, `train.cu:606`) — dự phòng nếu S4b sát trần.

## 3. Plan train 13B

### 3.1. Trên 2× T4 (16GB) — đường khả thi duy nhất

Thứ tự cố định theo §12.2, cộng nhánh fp16/ternary:

| Bước | Việc | Gate nghiệm thu |
|---|---|---|
| **0** | Đóng **G3**: 2 phiên ~11h tại 191M, int8+SR+Adafactor | ≥113/500 — fail thì dừng, không xây S4 |
| **1** | **P2b** per-op replay, đo α thật trên card | α ≤ 30; peak khớp `memmodel.py` ±5% |
| **2** | **2b-ii** grad_stream tại world=2 + clip (two-pass) | parity bitwise với đường không stream; xác nhận −49,5 GiB ở 13B (qua memmodel) |
| **3** | **P4** weight_shards=2, all-gather int8 code + scale qua shm | S4 vừa tại ctx ≤6144; peak đo thật ≤12,9 GiB/rank |
| **4** | **fp16 path** (hoặc ternary IMMA GEMM — mục 2.A.1) | 1.000 bước giảm từ ~12,7 ngày fp32 xuống ~2,9 ngày; loss drift so fp32 trong floor ở shape nhỏ |
| **5** | Chạy 13B: ctx 4096 (an toàn) hoặc 10240 (S4b α=20), 1.000 bước, nối phiên bằng `resume_leg`/`save_every` | ~6 phiên × 12h, log nguyên văn về `runs/`, bảng `runs/README.md` |

**Mốc trung gian khuyến nghị** (giữa bước 3 và 4): train **2,5B (L48/D2048) @ ctx 4096,
world=2** — một phiên rẻ nhưng bắt mọi cơ chế S3+S4 vận hành thật trước khi lên 13B.

**Dự toán thẻ** (khai trước theo lệ repo): bước 0 ~22h; bước 1–3 mỗi bước 1–2 phiên kiểm
chứng ~2–4h; bước 4 một phiên parity; bước 5 **~72h thẻ = 6 phiên 12h**. Các nhánh song
song (G3 ∥ P2b) chạy trên 2 account Kaggle khác nhau, không xếp hàng một account.

**Ràng buộc host** (G0 đã đo): RAM 31,3 GiB, MemAvailable tối thiểu 28,83 GiB,
`/dev/shm` 14,0 GiB. `ckpt_offload` ăn ~8,7 GiB pinned/rank ở 13B ctx 10240 (×2 rank =
17,4 GiB) — vừa, nhưng phải để slab pinned tách biệt shm mailbox.

### 3.2. Trên P100 — LOẠI cho 13B

- **Chưa có một số đo P100 nào** trong PLAN.md / README.md / runs — mọi số là T4
  (15.360 MiB, usable 14,56) và RTX 3060 (ratio ~0,59× kt/s, peak giống nhau).
- P100 đơn = world=1 → mất ZeRO-1, không có partner weight-shard. Chỉ riêng trọng số
  int8 của 13B ~13,3 GiB + activation → không vừa ~15,3 GiB usable.
- **sm_60 không có dp4a lẫn IMMA** (dp4a từ sm_61, IMMA từ Turing) → đòn ternary int8
  GEMM (mục 2.A.1) chết trên P100; không tensor core → fp16 chỉ ~2× qua fp16x2, so 8×
  trên T4.
- Vai trò duy nhất của P100: máy **parity/sanity shape nhỏ** (`make SM=60` khả thi vì
  code thuần fp32 + cuBLAS + cudaHostRegister, `Makefile:3-14` đã tham số hoá SM).

## 4. Kết luận

Engine hiện nay trần ở ~2,5B param. Muốn 13B trên 2× T4 phải đi hết đường găng
**G3 → P2b → 2b-ii → P4 → fp16/IMMA**, nhắm ô S4b (12,2 GiB/rank, ctx 10240);
P100 loại khỏi phương án 13B. Rủi ro lớn nhất không phải bộ nhớ mà là:
(a) G3 fail → toàn bộ nhánh int8 phải thiết kế lại; (b) α=30 chưa từng đo — nếu per-op
replay chỉ kéo xuống ~50 thì S4b vỡ và phải rơi về ctx 4096 (S4c) hoặc offload
optimizer; (c) tường thời gian fp32 (30 ngày/epoch) khiến fp16/ternary GEMM là
*bắt buộc*, không phải tuỳ chọn.
