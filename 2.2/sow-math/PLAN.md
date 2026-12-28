# sow-math 2.2 — kế hoạch tăng performance training và nâng scale lên 4B–13B @ ctx 10240

Đọc sau khi review toàn bộ engine train C/C++/CUDA trong `src/`. Mọi trích dẫn theo `file:line`
của bản hiện tại (main, sau bản vá lịch LR). Bản thảo lập kế hoạch:
`~/.commandcode/plans/sow-math-perf-and-scale-plan.md`.

## 0. Kết luận ngắn (đọc trước)

Engine này **đã tốt**: autograd arena + caching allocator best-fit/coalesce, grad-ckpt theo block,
ZeRO-1 không NCCL, Muon shard theo cả ma trận, 13 cổng test, parity xuyên phần cứng, lịch LR đã vá.
Trần hiện tại **không nằm trong thuật toán**, và nằm ở ba chỗ khác nhau hẳn nhau:

- **Throughput**: 27–35% MFU fp32. GEMM bị **tắt tensor core một cách chủ đích**
  (`CUBLAS_PEDANTIC_MATH`, `src/core.cu:440`) — đó là đòn bẩy lớn nhất còn lại (§B). Còn khoản
  **vocab 65536** (52,7% tham số, 27% FLOP của một bước) thì **đã có knob và đã có số đo tốc độ**
  (+29…+37% kt/s, peak gần nửa — §A1); cái còn thiếu là **số CHẤT LƯỢNG ở shape V221** và **số T4**.
- **ctx_len 10240**: hai wall — kernel WKV7 thuần tuần tự theo T với `grid(H, B)` (24 block trên
  30 SM ở shape deployed) và `atomicAdd` per-element cho grad của LN/GN/r_k/k_a, scale theo B·T.
- **4B–13B**: không phải vấn đề code. **Là vấn đề phần cứng.** §5 nói rõ bằng phép tính, và phép
  tính đó tái lập đúng số đã đo nên tin được.

## 1. Hiện trạng đã đo

| cái | số | nguồn |
|---|---|---|
| recipe deployed | `world=2 opt=muon zero_cut=ns overlap=1 ring=8` = **3,91 kt/s** | `runs/kaggle-h2dpin-t4.log` leg 5e |
| hệ số 2 rank / 1 rank | **1,78–1,85×** (adamw), **1,97×** (muon + `ns`) | bốn cặp card khác nhau, lặp lại |
| profile GPU | GEMM cuBLAS ~48%, WKV7 ~18%, AdamW 5,5%, `k_axpy` 4,1% | README §Đã sửa gì để có những số đó |
| MFU | 191 M × 6 FLOP = 1,146 GFLOP/token × 3.875 kt/s = **4,44 TFLOP/s / 16,28 peak = 27%** | tính từ số đo |
| chất lượng | **118/500**, in-range 118/118 ở 144,96 M token | `runs/kaggle-muon-anneal-t4.log` |
| state tĩnh | 16 B/param (fp32 AdamW) → 12 với ZeRO-1 → 11,1 với Muon | `plan=1` |
| exchange | **2,9 GB/s** qua `/dev/shm` + `cudaHostRegister`, `435+133 ms`/rank/bước | `runs/kaggle-phases-t4x2.log` |
| shape deploy V221 | `vocab_map=auto` ⇒ **90,76 M**, **+29…+37 % kt/s**, `peak` 4,21 → **2,01 GB** ở 1024 tok ckpt=1 — **số 3060**, **T4 chưa đo** | README §D + `runs/local-vocabmap-speed-3060.log` |

**Đọc hai dòng "chất lượng" và "shape deploy V221" cạnh nhau**: 118/500 của 2.2 đo trên
**V=65536 / 191,08 M**, còn 118/500 của 2.1 đo trên **V221 / 90,76 M** — hai model khác nhau. Chi tiết
và hệ quả ở §A1.

---

## 2. GÓI A — tăng kt/s trên shape hiện tại (an toàn, đo được, không đổi số học)

### A1. `vocab_map=auto` — **tốc độ đã đo, chất lượng chưa**; và nó mới là shape đối chứng đúng của 2.1

- `src/vocab.cu` + `src/train.cu:469-538` đã port xong map `compact` 65536 → 221 của 2.1 (ZIP +
  DEFLATE + `.npy`, không cần `-lz`), default vẫn `none` (`src/train.cu:141`), và **mọi** con số
  kt/s trong README.md dựng trên shape **V=65536**.
- **Số ĐÃ ĐO trên 3060** (README §D, log `runs/local-vocabmap-speed-3060.log`, corpus thật, seed 42,
  `ce_chunk=512 accum=1`, từng nhánh một trên cùng card):

  | tok/mb (`mb`×1024) | ckpt | `V=65536` | `V=221` | Δ | `peak` hai nhánh |
  |---|---|---|---|---|---|
  | 1024 | 0 | 3,96 | **5,44** | **+37 %** | 10,31 → **8,06 GB** |
  | 1024 | 1 | 3,20 | **4,13** | **+29 %** | 4,21 → **2,01 GB** |
  | 2048 | 1 | 3,84 | **5,02** | **+31 %** | 4,77 → **2,61 GB** |
  | 4096 | 1 | 4,23 | **5,61** | **+32 %** | 5,89 → **3,81 GB** |
  | 2048 và 4096 | 0 | **OOM** | **OOM** | — | trần **không nhích** |

  Kèm theo (log §3–§4, `runs/local-vocabmap-3060.log`): params **90.760.704** (đúng số 2.1 cite),
  `fp32 optim static` **3,06 → 1,35 GB**, `emb+head` từ **52,7 %** xuống **0,37 %**, và phần Muon
  nhận từ **44 % lên 93,6 %**. Cổng 13 `tests/vocab_map.py`: **36 checks / 0 fail**, 4 lần gate liền.
- Phép tính của tôi xác nhận cơ chế, không phải là một dự đoán cạnh tranh: head projection
  `rows×V×C×2` FLOP với rows=6144 là **618 GFLOP fwd**, ×3 (một fwd + hai GEMM bwd trong
  `bwd_ce`/`ce_l2wrap`) = **1,86 TFLOP / 7,0 TFLOP = 27% bước** — khớp chiều và độ lớn của +29…37 %.
- **Hai thứ README §D đã nói rõ và PLAN này giữ nguyên:**
  **(a)** `grad_ckpt=0` vẫn OOM ở cả hai bảng tại 2048 token ⇒ trần của chế độ không checkpoint là
  **activation, không phải vocab**; map chỉ đổi *điểm bắt đầu*.
  **(b)** tỉ **0,59×** của cặp T4 đo ở shape cũ **không tự suy** sang shape V221, vì shape mới đổi cả
  `emb`/`head` lẫn bề rộng CE ⇒ **số V221 trên 2× T4 là một phép đo thật, chưa phải con số suy ra.**
- **Cái còn thiếu, và nó không cần thêm code:**
  1. **Số tốc độ trên đúng 2× T4** ở `vocab_map=auto` (README chỉ có số 3060; ~8,1 h/epoch một card
     là con số 3060).
  2. **Số CHẤT LƯỢNG ở shape V221** — và đây là điểm nặng hơn "một A/B để tham khảo": README §D ghi
     `116/500` rồi `118/500` của 2.2 đo trên **191,08 M / V=65536**, còn đối chứng 2.1
     (`118/500`, in-range `118/118`) là **V221 / 90,76 M**. Tức câu "2.2 chạm mốc 2.1 bằng 74 % số
     token" đang so **hai model khác nhau**, và khác theo hướng **bất lợi cho 2.2** (loss khởi điểm
     `ln 65536 = 11,09` thay vì `ln 221 = 5,40`). Một phiên `V=221` chạy trọn tới `exit_tokens` và
     chấm 500 câu **mới là phép so cùng shape với 2.1**, và nó có thể nói lại kết luận §B của README.
  3. Vì vậy đây vẫn là **P0**: nó là run chất lượng *chuẩn nhất* mà engine từng có, không phải một
     nhánh tối ưu.
- Lưu ý thứ tự: **A1 đổi hình dáng của A3/A5.** Toàn bộ phần thưởng "xoá hai lần quét `[V,C]`"
  (~800 MB traffic/micro-batch ở `emb`) là của **V=65536**; ở V221 nó teo còn 0,34 M param ⇒ gần
  bằng 0. Nếu quyết định deploy ở V221 thì A3 vẫn đáng làm (vì nó còn là 400 launch/bước, phần
  không liên quan vocab), nhưng **phải đo lại phần thưởng đó riêng**, không cộng dồn.

### A2. Bỏ readback chặn mỗi micro-batch — từ ~8 điểm sync/bước xuống 1

> **Đã làm + đã đo (§10.3): số học không đổi, nhưng bước KHÔNG ngắn ra — ngược lại, chậm hơn
> 0,2…0,6 % ở cả bốn cặp đo.** Cái chờ chỉ đổi cột, giống hệt bài học `pin_h2d`. Giữ code vì nó bỏ
> thật 2 lần cạn pipeline mỗi bước ở `accum=3` (và bit-trung tính), **không** ghi là speed win.

- `src/train.cu:965` `cudaMemcpy(&lv, loss->d, 4, cudaMemcpyDeviceToHost)` nằm **trong vòng accum**
  ⇒ pipeline cạn `accum` lần mỗi bước. Ở `accum=3`, `world=2`, `pin_h2d` đã được chứng minh là
  **không** mua được gì vì đúng cái chờ này (`runs/kaggle-h2dpin-t4.log`: bước +0,7%), và README
  đã chỉ tên việc còn lại là "bỏ lần readback loss mỗi step".
- Cộng thêm: `bwd_ce` đọc `n->out->grad` bằng D2H chặn (`src/ops.cu:418`), `AdamW::gsq()`
  (`src/adamw.cu:85`), `Muon::gsq()` (`src/muon.cu:155`), `ddp::share_norm()`. Ở `accum=3` tổng
  **8 lần chờ mỗi bước**.
- Sửa: cộng dồn loss **trên device** vào một buffer `[1]`, chỉ readback theo `log_every`; `gsq()`
  của AdamW+Muon gộp thành **một** kernel trên flat buffer (A3); `gval` của CE lấy constant 1.0 trên
  đường train thật — phép chia trung bình đã có `scale()` trên device làm rồi (`src/train.cu:971`).
- Đo: `phases=1`, cột `fwd host` và `sync`; cổng `tests/phases.py` giữ accounted ≥ 90%.

### A3. Flat parameter buffer — giảm ~500 launch/bước xuống ~50, và xoá hai lần quét `[V,C]`

- `AdamW::init` và `Muon::init` **đã** tính span phẳng theo thứ tự checkpoint
  (`src/adamw.cu:50-51`, `src/muon.cu:107-108`) và `ddp` đã shard trên đúng vector phẳng đó. Nhưng
  weights/grads/m/v vẫn là tensor **rời** ⇒ `zero_grad()` = ~400 launch `k_fill` (`src/core.cu:254`),
  `gsq` và `apply` mỗi cái thêm ~400 launch nữa.
- Sửa: cấp `p_flat`, `g_flat`, `m_flat`, `v_flat` (4 allocation); `Param` chỉ còn
  `(off, numel, shape)`. Khi đó zero_grad = 1 memset, gnorm = 1 kernel, AdamW = 1 kernel, và exchange
  của DDP đọc thẳng từ `g_flat` (bỏ luôn bước staging per-piece cho weights).
- BONUS cùng chỗ, và nó to hơn nó tưởng: `src/ops.cu:545` cấp `mk(tab->shape,true)` (zero cả bảng
  `[V,C]`), `k_emb_b` atomicAdd từng phần tử (`src/ops.cu:541`), rồi `accum_grad` axpy cả bảng
  ⇒ **~800 MB traffic để chuyển 19 MB gradient hữu ích, gấp ~40×**. Với flat buffer thì scatter-add
  thẳng vào `g_flat` của `emb`, không temp không axpy. Cùng pattern cho `dheadW` (`src/ops.cu:420`).

### A4. Vectorise toàn bộ elementwise: `float4` + grid-stride

- Mọi kernel elementwise đang **1 phần tử / thread** với block 256: macro `LAUNCH(n)` ở đầu
  `src/ops.cu`, `k_axpy` (`src/core.cu:272`), `k_adamw`, `k_mom`, `k_apply`, `k_scalef`, `k_mulf`,
  `k_baddv_f`…
- Trên cả 3060 lẫn T4 các kernel này **bandwidth-bound**; 4 phần tử/thread là mức cần để bão hoà.
  `k_axpy` chiếm 4,1% ⇒ dự kiến còn ~1,5%; phần phi-GEMM còn lại (~32% bước) giảm 1,5–2×.
- Làm một lần bằng một macro `SOW_VEC` áp cho các kernel 1-D. **Không đổi thứ tự phép tính** — phải
  bit-identical thì `dpcheck` và `parity_py.py` mới còn là bằng chứng.

### A5. Thay `atomicAdd` per-element bằng block-partial (6 kernel) — đây là wall của ctx dài

- `src/ops.cu:239` (LN bwd), `src/ops.cu:281` (GN bwd), `src/ops.cu:480` (r_k bwd),
  `src/ops.cu:513` (k_a bwd), `src/ops.cu:541` (emb bwd), `src/ops.cu:40` (`k_axpyv`).
- Mỗi cái đang làm **B·T lần atomicAdd cho mỗi channel**. Ở ctx 512 chưa đau; ở ctx **10240** với
  B=2 và C=4736 là 20.480 atomic trên mỗi channel.
- Khuôn đã có sẵn trong repo và đã được chứng minh đúng: `k_gsq` (`src/adamw.cu:15`) và
  `k_wtern_sum` (`src/ops.cu:171`) — gom tổng vào shared theo block, cap grid, **một atomic mỗi
  block**, và giữ nguyên thứ tự cộng để `scale`/tổng giống nhau từng bit.

### A6. Cache mã ternary trong một step (đỡ 2× requant khi `grad_ckpt=1`)

- `src/ops.cu:208` `wternary(W->d, Weff->d, W->numel)` chạy trong `ternary_linear`, và block được
  forward **hai lần** khi `grad_ckpt=1` (lần 1 ở `src/model.cu:212-215`, lần 2 recompute ở
  `src/model.cu:272`) ⇒ 12·C² phần tử được đọc **và viết fp32** hai lần mỗi bước.
- 2.1 đã có `cache_codes=True`; README §Khác đã ghi sẵn "một điểm có thể lấy lại ~một phần chi phí
  checkpoint". Invalidate trong `apply()` — một `step_id` trên tensor, không phải một knob mới.
- Thu hồi một phần của khoản **−22% kt/s** mà `grad_ckpt=1` đang phải trả.

### A7. Batch hoá Newton-Schulz

- `src/muon.cu:219-224`: **15 GEMM × 72 ma trận, gọi tuần tự**, mỗi cái `m0×n0×m0`. Tốn
  **587,8 ms gpu/bước trên T4** (= 18,5% của bước 3,17 s) và 293 ms trên 3060.
- 48 ma trận `[C,C]` (receptance/key/value/output) **cùng shape** ⇒ `cublasGemmStridedBatchedEx`
  gộp 48 lời gọi thành 15; hai họ `[4C,C]`/`[C,4C]` thành hai batch nữa.
- Điều kiện: các ma trận trong một batch phải contiguous trong bộ nhớ. **A3 làm điều này thành
  miễn phí** — với bitnet, bốn ma trận `[C,C]` của mỗi block là liền nhau trong checkpoint order.
- Dự kiến −25…−40% thời gian NS (chủ yếu là launch overhead + tile reuse) ⇒ **+5…+7% kt/s**.

---

## 3. GÓI B — math mode tường minh, không `auto`, parity-gated

### B0. Chẩn đoán

`src/core.cu:440`: `cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH)` — **tắt chủ đích mọi tensor core**,
kể cả TF32 trên Ampere và FP16 trên Turing. Đây là lý do GEMM (48% thời gian) chạy ở 27–35% MFU, và
là đòn bẩy đơn lẻ lớn nhất còn lại. Nó tồn tại vì port nhằm tái lập *bit-for-bit* đường fp32-eager
của 2.1 — mục đích đúng, nhưng nó không cần phải là mục đích **duy nhất**.

### B1. Thiết kế knob — không có auto, tên phải đúng nghĩa như nó chạy

`math=fp32 | tf32 | fp16`, mặc định `fp32` (giữ nguyên mọi baseline đã ghi):

- `fp32` = `CUBLAS_PEDANTIC_MATH` như hôm nay.
- `tf32` = `CUBLAS_TF32_TENSOR_OP_MATH`, **chỉ cấp khi compute capability ≥ 80**; trên T4 (sm_75)
  **từ chối rc=2** kèm lý do in ra log — đúng cái luật đã áp dụng cho bf16.
- `fp16` = `cublasGemmEx` input `CUDA_R_16F`, **compute `CUDA_R_32F`**, accumulate fp32. Storage của
  weight/activation vẫn fp32; chỉ phép nhân đi qua tensor core.
- Không có nhánh "tự chọn theo tốc độ". Gate bằng capability thật, in lý do từ chối, một mode sai
  thì error chứ không âm thầm rơi xuống đường khác.

### B2. Trần lý thuyết, nhân ra từ chính phép đo 27% MFU

| máy | fp32 hiện tại | tf32 | fp16 (accumulate fp32) |
|---|---|---|---|
| 2× T4 (sm_75) | 3,91 kt/s | **không có TF32 ⇒ từ chối** | FP16 peak 65 TF/s vs 16,3 fp32 ⇒ GEMM −75% ⇒ **~+55% kt/s** |
| 1× 3060 (sm_86) | 3,94 kt/s | TF32 25,5 vs 12,7 TFLOPS ⇒ **~+40%** | ⇒ ~+65% |

### B3. Nghiệm thu bắt buộc — không có bước này thì không merge

1. `gradcheck` vẫn ALL GREEN (kernel tay không đổi gì).
2. `parity_py.py`: loss/hidden/grad vs 2.1 fp32-eager — **phải nêu rõ** độ lệch tăng bao nhiêu so
   với sàn fp32, không được im lặng.
3. `dpcheck` + `tests/dp_overlap.py` xanh theo sàn noise **của chính mode đó** (lấy từ hai run
   cùng mode, theo đúng bài học dpcheck).
4. **A/B đào tạo thật trên corpus**, lịch lr anneal trọn (`exit_tokens` khớp token của kế hoạch):
   8.800 bước rồi chấm 500 câu, so với reference **118/500** đã đo. Không chấp nhận điểm của một
   run cắt đuôi — đó chính là bài học `runs/kaggle-muon-qual-t4.log`.
5. Nếu điểm thấp hơn reference ⇒ **giữ fp32**, báo lỗ, không đổi default.

### B4. fp16 cho activation là việc riêng, không gộp vào B1

B1 chỉ đổi **phép nhân ma trận**. Cất activation bằng fp16 là đổi footprint always-on và có rủi ro
range thật; nếu đụng range thì mở rộng tensor đó về fp32 **đúng chỗ overflow**, không vòng tránh.
Tách thành mục 3 của C2, làm sau B1 và C1, và đo range thật trước khi viết kernel.

---

## 4. GÓI C — ctx_len = 10240

### C1. Kernel WKV7: song song theo chunk (việc trung tâm của cả gói)

- `src/wkv7.cu:129,135`: `dim3 grid(H, B), blk(64)`. Ở shape deployed `B=2, C=768 ⇒ H=12`
  ⇒ **24 block cho 30 SM**, mỗi block chạy `for t = 0..T-1` **thuần tuần tự** với 2 `__syncthreads()`
  **mỗi bước thời gian**. ctx 10240 ⇒ 20.480 barrier mỗi block, và **số block không đổi theo T**.
  Đây là lý do recurrence là 18% ở ctx ngắn và sẽ là 60%+ ở ctx dài.
- `src/wkv7.cu:14` fwd giữ `float state[N]` = 64 register/thread; `src/wkv7.cu:59` bwd giữ
  `stateT/dstate/dstateT` = **192+ register/thread với block đúng 64 thread** ⇒ gần như chắc chắn
  **spill local memory**. **Bước 0 của gói C: thêm `--ptxas-options=-v` vào Makefile và đọc cột
  `spill`** — khỏi đoán.
- Điều kiện để song song **đã có sẵn trong kernel**: nó đã lưu state tại **mọi** ranh giới chunk
  (`s_[B,H,T/CHUNK,N,N]`, `src/wkv7.cu:41-44`). Phép cập nhật state là **affine theo S**:
  `S ← M_{w,a,b}(S) + k vᵀ`, nên:
  - **Pass A**: mỗi block phụ trách `K` chunk liên tiếp, chạy từ S=0, xuất ra delta cộng với toán tử
    compaction của cả đoạn. Parallelism: `B·H·⌈T/(K·CHUNK)⌉` block, tức **×⌈T/(K·CHUNK)⌉**.
  - **Pass B**: scan (Blelloch) trên các cặp `(M, c)` — chỉ `T/(K·CHUNK)` phần tử, mỗi cái N×N.
  - **Pass C**: replay song song từng đoạn với S đầu đúng, tính `y` và `sa`.
  - Backward: cùng cấu trúc, đi ngược.
- Hai kết quả, và cái thứ hai quan trọng hơn: recurrence **không còn tăng tuyến tính theo T về
  wall-clock**, và **chính cơ chế này cho phép chia T ra nhiều rank (context parallel)** — vì với
  linear recurrence, "split theo chunk" và "split theo head" chỉ cần đổi state ở ranh giới, rẻ hơn
  hẳn RingAttention của softmax. Đây là con đường ctx 10240 **trên nhiều card**.
- Gate: `gradcheck` họ recurrence, và `parity_py.py` so **từng phần tử** (bài học `k_layout`: bug
  3/4 tile không được ghi chỉ hiện ra thành NaN sau vài trăm bước).

### C2. Bộ nhớ activation ở ctx dài (số thật, C=4736, L=48, B=1, T=10240)

| object | fp32 @ ctx 10240 | ghi chú |
|---|---|---|
| một tensor `[B,T,C]` | 194 MB | đơn vị tính của các dòng dưới |
| I/O của recurrence (6 vào + 6 grad + y + sa) | **~2,7 GB** | `src/ops.cu:366-367` cấp đủ 6 tensor grad |
| `s_` chunk states | **0,78 GB** | N×N cứ mỗi 16 bước |
| phần còn lại của một block (~16 tensor) | ~3,1 GB | time_shift, LoRA, norms |
| FFN `[B,T,4C]` × 3 | ~2,3 GB | `ffn_ratio=4` |
| **cộng một block live, `grad_ckpt=1`** | **≈ 8,9 GB** | **per micro-batch, per rank** |

Bốn đòn, xếp theo hiệu quả / độ chắc chắn:

1. **`s_` interval** 16 → 128 (lưu state mỗi 128 bước, recompute bên trong 8 chunk): −0,68 GB, chỉ
   đổi *chỗ* recompute, **không đổi số học**.
2. **Checkpoint mịn hơn**: đơn vị hiện tại là *cả block* (vòng `for i` trong `Model::forward`,
   `src/model.cu:210-221`); tách attention | FFN | recurrence ⇒ peak mỗi block live 8,9 → ~5 GB.
3. **fp16 cho các tensor I/O của recurrence**: −50%, nhưng phải có fp32 ở đúng chỗ overflow (B4).
4. **`ce_chunk`**: với V=221 (A1) mục này gần như biến mất; với V=65536 nó là
   `ce_chunk × V × 4 × ~16 buffer` = 512 × 65536 × 4 × 16 = **2,1 GB**. Một lý do nữa cho A1.

### C3. Những thứ vỡ hẳn ở ctx dài — **đã đo lại: một nửa là tôi nói quá**

- `src/data.cu:143-147`: `sample()` đi **từng token trên host** cho `B·T`.
- `Dataset::advance()` (`src/data.cu:114-128`) thì **KHÔNG** đi từng token trên đường corpus: nó rút
  **`B` offset mỗi lần gọi `sample()`**, chỉ đường **synthetic** (không corpus) mới rút `B·T`.
  ⇒ Bản trước của PLAN này ("resume 8.800 bước ở ctx 10240 = ~5,2 tỷ vòng lặp host, chết theo nghĩa
  đen") là **SAI**: số đúng là **52.800 draw** cho đường corpus (`8800 × accum=3 × B=2`), tức dưới
  1 ms, và **540,7 triệu draw** cho đường synthetic. Số đo ở §10.4 đã bắt lỗi này.
- Vẫn đáng sửa, nhưng vì lý do khác: vị trí của một stream là **state**, không phải **khoảng cách**.
  `advance()` tái lập đúng vị trí bằng cách đi bộ, nên nó đổi theo `B`/`T` của lệnh resume và nó trả
  giá O(số bước) thay vì O(1). đường corpus thì rẻ, đường synthetic thì không — xem §10.4.
- `src/model.cu:333` `write_leaf` và `src/train.cu:1002`: mỗi leaf một `std::vector<float>` host +
  D2H **chặn** ⇒ leaf to nhất = 201 MB tạm thời ở V=65536, và ở 13B là 1,24 GB. Đã sửa + đo ở §10.5.

---

## 5. GÓI D — 4B … 13B

### D0. Trần phần cứng — nói thẳng, bằng phép tính

FLOP/token ≈ `6·P` (BitNet ở đây vẫn nhân bằng fp32 GEMM; chưa tính 2:4 sparsity). MFU đo thật của
engine = **27%**. Epoch của repo = 144,95 M token.

| phần cứng | fp32 | fp16/tf32 (B1) | giờ/epoch 4B | 7B | 13B |
|---|---|---|---|---|---|
| **2× T4 16 GB (Kaggle)** | 4,4 TF/s | ~19,5 TF/s | **9 ngày** | ~16 ngày | **~60 ngày ⇒ BẤT KHẢ** |
| 1× 3060 12 GB | 4,5 TF/s | ~9 TF/s | 22 ngày | — | — |
| 4× A100-40 (TF32) | — | ~250 TF/s | **~35 min** ✅ | ~1 h | ~2 h (đủ tốc, **thiếu bộ nhớ**) |
| 8× L4 24 GB | — | ~390 TF/s | ~22 min | ~40 min | **~8 h** ✅ |
| 8× A100-80 | — | ~1.000 TF/s | — | ~25 min | **~31 min** ✅ |

*Đối chiếu để tin cột đầu:* cùng công thức cho 191 M cho ra **4,27 kt/s**, số đo thật là **3,87**
⇒ sai số 10%. Phép chiếu "một epoch trọn trên hai card ≈ 10,4 h" đã ghi trong README cũng cùng loại
thước, nên bảng trên không phải một ngoại suy mù.

**Bộ nhớ** (B/param, rồi tổng GB cho model):

| recipe | B/param | 4B | 7B | 13B |
|---|---|---|---|---|
| fp32 AdamW, `world=1` | 16 | 64 GB | 112 GB | 208 GB |
| + ZeRO-1, 2 rank (hiện tại) | 12 | 48 GB | 84 GB | 156 GB |
| + ZeRO-2 (shard grad), 8 rank | 5,5 | 22 GB | 38,5 GB | **71,5 GB** |
| **v3 storage** (int8 master + Adafactor factored, **không lưu grad**), 1 card | **~1,2** | 4,8 GB | 8,4 GB | **~15,6 GB** |

Hàng cuối là thiết kế **đã có trong repo** ở `../../2.0/sow-math-c/` (xem D3), không phải một đề
xuất mới: `0,94 × 1,02 + 0,06 × 4 ≈ 1,2 B/param`. **Nó đổi hẳn kết luận về bộ nhớ**:

- **13B về weight+state là VỪA một card 16–24 GB.** Vấn đề bộ nhớ của 13B, tự nó, đã có lời giải
  trong repo từ trước — và §D3 nói vì sao 2.2 chưa lấy được nó.
- Cái **không** vừa là **activation của ctx 10240**: §C2 tính ~8,9 GB *cho một block live*, cộng
  thêm vào 15,6 GB kia ⇒ **13B @ ctx 10240 cần 24–40 GB/card**, không phải 16.
- Và cái **không có lời giải nào cả** là **tính toán**: hàng fp32 của bảng trên.
  ⇒ **13B trên 2× T4 bị bởi tốc độ, không bị bởi bộ nhớ.** Hai việc đó đừng trộn vào nhau khi
  đọc: D2–D3 là chuyện bộ nhớ, D0 là chuyện giây.

**Kết luận phải ghi rõ, và nó không dễ nghe:**

- 2× T4 chỉ với **~0,4 B** là một epoch trọn nằm trong một phiên. Con số đó khớp 191 M @ 10,4 h.
- **4B trên 2× T4: bộ nhớ không còn là vấn đề** (4,8 GB state theo hàng v3, cộng activation ctx
  10240 ~8,9 GB/rank ⇒ vừa 14 GB usable). Cái chặn nó là **9 ngày/epoch**. Trên máy này 4B là bài
  toán bộ nhớ *đã có lời*, bài toán tốc độ *không*.
- 7B–13B cần **≥4 card A100-class hoặc 8× L4** cho **tốc độ**, và cần **24–40 GB/card** cho
  **activation ở ctx 10240**. Engine 2.2 phải làm được cả hai vế (D2–D5), nhưng phần cứng là một
  phần của đề bài — không phải thứ một knob bộ nhớ nào xoá được.

### D1. Shape đích

`head_size=64` là giá trị duy nhất được compile và `n_embd % head_size == 0` bị chặn ở
`src/train.cu:447`. Công thức tham số đã kiểm chứng với repo:
`block = 12·C² + 0,08·C²` ⇒ **P ≈ L · 12,08 · C² + 2·V·C** (khớp 7.534.080/block ở D=768 và khớp
191,08 M tổng ⇒ tin được ở C lớn).

| model | L | D | heads | params |
|---|---|---|---|---|
| 4B | 32 | 3200 | 50 | **3,96 B** |
| 7B | 32 | 4224 | 66 | **6,90 B** |
| 13B | 48 | 4736 | 74 | **13,01 B** |
| (13B chẵn hơn) | 40 | 5120 | 80 | 12,66 B |

Với `vocab_map` (V=221) thì `emb`+`head` chỉ còn 0,03% ở các cỡ này ⇒ **vấn đề vocab của §A1 là
vấn đề của shape nhỏ, và nó biến mất khi scale**. Đây cũng là lý do A1 phải đo *trước*: nó là phép
thử rẻ nhất cho một cơ chế sẽ quyết định shape 4B+.

### D2. ZeRO-2: shard luôn gradient (bớt 4 B/param/rank)

`AdamW::zero_grad` hiện zero **toàn bộ** grad trên mọi rank, trong khi `ddp::reduce_grads()` **đã là
reduce-scatter** ⇒ phần grad một rank không sở hữu là byte chết. Cấp `g_flat` theo
`ddp::owned_range()` (dùng lại đúng logic slice đã có ở `src/adamw.cu:63`), `accum_grad` ghi vào
buffer local chưa shard trong micro-batch rồi scatter một lần cuối bước.
Chi phí thật: `grads_ready()`/`pend[]`/`fin[]` của `overlap=1` (điểm release ở
`src/model.cu:264-278`) phải tính lại trên local buffer, và cổng `dpcheck` phải chạy lại từ đầu.
Hiệu quả: 9 → 5,5 B/param ở W=8; **trên W=2** 12 → 8 B/param (**−33% state**, và −0,71 GB/rank
nữa trên đúng shape 191 M đã đo).

### D3. Lấy thiết kế storage của `2.0/sow-math-c` (v3) sang 2.2 — không phải phát minh lại

**Việc này đã được thiết kế xong trong repo, ở một nhánh khác.** `../../2.0/sow-math-c/` dựng
 đúng cái đường này và đã có bằng chứng từng phần (M2 forward PASS, M3 optimizer PASS,
**chưa có backward** — trích từ README gốc, dòng 9). Ba món của nó, nguyên văn theo cấu trúc:

- `SowQW` (`2.0/sow-math-c/include/sow.h:54-59`): **master int8 `[rows,cols]` + scale fp32
  `[rows]`** cho sáu ma trận ternary của mỗi block ⇒ **1,005 B/param** thay vì 4.
- `SowAdaf` (`include/sow.h:61-72`): Adafactor **factored** — `sq_row[rows] + sq_col[cols]` thay
  cho ma trận `v` đầy đủ, **và không có `m`** ("any beta1 would reintroduce a full-size buffer and
  defeat the point") ⇒ ~(R+C)·4 B trên R·C param ≈ **0,01 B/param** cho ma trận lớn.
  Cộng **stochastic rounding** khi ghi trả về int8 (`stochastic` = unbiased write-back).
- **Gradient không bao giờ được lưu** (`src/cuda/adafactor.cu:12-14`): mỗi ma trận được step ngay
  khi `dw` của nó tồn tại rồi bỏ buffer ⇒ **0 B/param cho grad**, và `src/forward.c:6-11`:
  **một weight duy nhất được materialise tại một thời điểm**, codes build vào một buffer dùng lại.

Cộng lại: **~1,2 B/param** cho 13B ⇒ **15,6 GB**, tức weight+state vừa một card 16 GB.
Đó là con số của hàng "v3 storage" ở D0, thay cho ước lượng 3 B/param tôi đặt trước đó.

**Vì sao 2.2 chưa có nó, và ba chỗ phải giải quyết trước khi copy:**

1. **Xung đột với DP.** `ddp::reduce_grads()` của 2.2 **cần gradient nằm trên card để đẩy sang
   peer**; nguyên tắc "không lưu grad" của v3 là nguyên tắc của **một card**. Trên `world≥2` phải
   chọn: hoặc giữ grad fp32 cho tới hết bước (mất 4 B/param, quay về ~5 B/param), hoặc reduce-scatter
   **int8/fp16** trên đường đi (đổi số học của tổng liên-rank ⇒ `dpcheck` chạy lại từ đầu).
2. **Xung đột với Muon.** Newton-Schulz cần **cả ma trận fp32/fp16 trong tay** và buffer momentum
   đầy đủ `[R,C]` (4 B/param, `src/muon.cu:130-135`). Adafactor factored **không có buffer nào cả**.
   Hai lựa chọn, và nó đổi cả recipe đã ghi điểm 118/500: *(a)* Muon chỉ cho phần **không** ternary
   (6% — quá ít để có nghĩa), *(b)* bỏ Muon ở cỡ 4B+ và xác nhận lại chất lượng bằng một recipe
   AdamW/Adafactor. **Không được âm thầm đổi optimizer rồi so điểm với run Muon.**
3. **Xung đột với chính vòng lượng tử hoá hiện tại.** 2.2 **không có master int8**: nó đọc fp32
   `W->d` và requant **mỗi lần đi qua** (`src/ops.cu:208`), tức `Weff` fp32 được tạo ra hai lần mỗi
   bước (A6). Đổi sang SowQW nghĩa là master được **cập nhật bằng SR** thay vì fp32 → mất cái
   "master đủ lớn để không mất bước cập nhật" mà README 2.2 đã nêu là điều kiện của AdamW
   (`train.cu:836-837`), và **SR phải đúng về thống kê**, không phải `round()`.
4. **ERT là bắt buộc**, và repo đã có tiền lệ thất bại để nhớ: nhánh fp16 chết vì dải số
   (root README §2 — cả 3 epoch fp16 đều 0/500), và `V3_TRACKING.md`/`sow-ternary/README.md` đã ghi
   cái bẫy "update nhỏ hơn 1 ulp biến mất". Gate của D3 vì thế **chỉ có thể là 118/500 ở cùng số
   token**, đo trên corpus thật — không phải loss, không phải test kernel xanh.
5. **Thứ tự hợp lý**: mang **planner** của v3 sang trước (`sow_math_train.py` đã có "planner ngân
   sách VRAM", và 2.0 v2 đã chạm **1,32B trên 16 GB** với Adafactor ~8 B/param —
   `2.0/sow-math/README.md:312`), rồi mới mang storage. Planner cho biết con số trước khi đốt card.

### D4. `world > 2` — và vì sao `/dev/shm` không đi xa được

- `src/train.cu:550` chặn cứng `world != 2`; transport là 2 slot `/dev/shm` + `cudaHostRegister`.
- **Phép tính quyết định**: lượng đổi mỗi bước = `2 · P · 4 B`.
  191 M ⇒ 1,53 GB/bước, đo **2,9 GB/s** ⇒ 568 ms — **khớp đúng `435+133 ms`** đã ghi
  (`runs/kaggle-phases-t4x2.log`) nên thước này tin được.
  **13 B ⇒ 104 GB/bước ⇒ ~36 GIÂY mỗi bước chỉ để đổi gradient.** Cùng số đó qua NVLink A100
  (300 GB/s) = 0,35 s; qua PCIe P2P (~16 GB/s) = 6,5 s. Và `STAGE_ELEMS = 1<<23`
  (`src/ddp.cu:33`) với window 4,19 M phần tử thành **1.573 vòng mỗi bước**.
- Đề xuất: **giữ nguyên** transport `/dev/shm` cho `world=2` (nó đã được chứng minh bằng số và
  không có dependency), thêm **`transport=nccl` tường minh** cho `world>=4`. Lý do phải là NCCL chứ
  không phải mở rộng shm: trên 4–8 card có NVLink/P2P, một transport staging đi qua host **vĩnh
  viễn chậm hơn ~10× và không có knob nào sửa được**. Ghi rõ đây là dependency mới, giữ
  LICENSE/NOTICE theo luật tích-bên-trong-cây, và build vẫn phải chạy trên image Kaggle không có
  `-lcuda`/`-lz` (bài học bug #2 và #4 của run Kaggle đầu tiên).

### D5. Những việc cho 13B mà chưa ai ghi ở đâu

- **Init trên device.** `src/model.cu:54-146` sinh từng tham số bằng `std::vector<float>` host +
  Box-Muller **scalar trên CPU**, rồi `from_host`. head `[65536,4736]` = 309 M float = **1,24 GB host
  buffer cho riêng một leaf**; cả model là **~52 GB host** đi qua từng leaf một, mất hàng phút CPU.
  ⇒ kernel init trên device, RNG counter-based (splitmix64/philox), seed dẫn xuất từ `param_index`
  để giữ đúng phân phối và vẫn tái lập được.
- **Checkpoint async + streaming.** `write_leaf` (`src/model.cu:331-335`) D2H chặn cả một leaf vào
  vector host rồi `fwrite`; 13 B là **52 GB** giữa lúc train, và với `save_every=500` thì mỗi lần
  save dài hơn cả 500 bước. ⇒ pinned ring + một thread writer, ghi streaming theo block, không
  buffer cả leaf.
- **`load_checkpoint` không chặn `numel`.** `read_leaf` (`src/model.cu:336-347`) tin `dims` từ file
  và `resize(numel)` mà không có trần nào: một header hỏng ⇒ xin hàng TB. Thêm chặn trên theo cfg8.
- **`sow-final.pt` ghi cả khi vòng lặp đã `break`.** `src/train.cu:1141` dùng `step0+o.steps` cho
  cả đường `bench`/`dump`/`muoncheck` (`src/train.cu:1013`, `:1047`, `:1073`), tức **mỗi bench arm
  ghi một checkpoint vô nghĩa** — 2,3 GB hôm nay, 52 GB ở 13 B, ngay trong kernel Kaggle.
  Chặn bằng `if(!o.bench && !o.dump && !mu_rec)`.
- **`plan=1` phải thành bảng khả thi.** Hiện nó in ba dòng hard-code
  (`src/train.cu:302-305`: "4B needs 64 GB … 4-7B INFEASIBLE") thay vì tính từ config thật. Đổi
  thành: input `(P, ctx, micro_bsz, accum, world, math, offload)` → output GB/rank (state +
  activation + CE + scratch), FLOP/token, kt/s chiếu theo MFU đã đo, **giờ/epoch**, và một lời kết
  `FEASIBLE / INFEASIBLE: <lý do nào chạm trước — bộ nhớ hay tính toán>`.
  Đồng thời thay ước lượng activation hiện tại (`src/train.cu:293-299`, "24 vector/token/layer",
  tự nhận là *lower bound*) bằng mục tiêu đo được của C2.

### D6. Đã kiểm: không có rào cản 32-bit

`Tensor::numel`, `volume()`, `buf_bytes()`, offset của `ddp`, `read_leaf` đều `int64_t`/`size_t`.
`linalg::gemm(int M, int N, int K, …)` (`src/core.cu:449`) nhận `int` cho **từng chiều** — an toàn ở
mọi shape trong tài liệu này (chiều lớn nhất là V=65536); chỉ cần đổi nếu một chiều vượt 2³¹.
Grid dims (`(int)R`, `(int)(R*groups)`, `(int)BH`) đều < 2³¹ ở ctx 10240. Nên: **việc của 13B là bộ
nhớ + băng thông + launch count, không là số học 32-bit.** Ghi lại để không ai đi sửa thứ đã đúng.

---

## 6. Thứ tự đề xuất

| # | việc | đổi thuật toán? | đổi số học? | rủi ro | phụ thuộc | trạng thái |
|---|---|---|---|---|---|---|
| 1 | **A1** phiên V221 trên 2× T4: tốc độ + **chất lượng 500 câu** (không cần code mới) | không | có (V khác) | thấp | — | ✅ **đã đo** — T4: +34,3 %, 118/500 (README §D); 3060 shape deploy: **+29,1 %** §10.1 |
| 2 | **C3** `.dsam` cho vị trí sampler + ckpt stream | không | không | thấp | — | ✅ **đã làm + đã đo** §10.4/§10.5 (claim "5,2 tỷ draw" trong bản trước là SAI, đã sửa) |
| 3 | **A2** một sync/bước | không | không | thấp | — | ⚠️ **đã làm, kết quả ÂM** — chậm hơn 0,2…0,6 %, giữ code, không ghi là tốc độ (§10.3) |
| 4 | **A4** `float4` elementwise | không | phải bit-identical | thấp | — |
| 5 | **A5** block-partial thay atomic (6 kernel) | không | giữ thứ tự cộng | thấp | — |
| 6 | **A3** flat param buffer | có (kết cấu) | không | trung | 5 |
| 7 | **A6** cache ternary code | không | không | thấp | — |
| 8 | **A7** batch NS | không | thứ tự GEMM đổi | trung | 6 |
| 9 | **C1** chunk-parallel WKV7 (đo spill trước) | **có** | phải parity từng phần tử | **cao** | — |
| 10 | **B1** `math=tf32/fp16` tường minh | không | **có** | trung | gate 118/500 |
| 11 | **C2** `s_` interval + checkpoint mịn | không | không | thấp | 9 |
| 12 | **D2** ZeRO-2 | có | không | trung | 6 |
| 13 | **D5** init device + `plan` khả thi + guard `sow-final` | không | đổi seed run mới | thấp | — |
| 14 | **D4** NCCL + `world=4/8` | có | dpcheck lại | trung | 12 |
| 15 | **D3** port storage v3 (`SowQW` + Adafactor factored + SR) sang 2.2 | có | **có** | **cao** | 1, 10, 12 |
| 16 | **D1** chạy thật L32/D3200 rồi L48/D4736 | — | — | — | tất cả |

Bốn việc đầu **không đổi một bit nào của quỹ đạo** và lấy phần lớn lãi throughput.

## 7. Quy tắc kiểm chứng (áp cho mọi gói)

1. Mỗi gói một **A/B trên corpus thật**, hai nhánh trong **cùng một session**, cùng cặp card, cùng
   seed — không dùng micro-benchmark kt/s đơn lẻ làm bằng chứng.
2. Bảng số bắt buộc, **chép nguyên văn từ log**: `kt/s`, `ms/bước`, `peak GB`, `vram GB`,
   `phút/epoch`, `loss`, và trạng thái các cổng. Số suy ra bằng phép chia phải ghi nhãn *không đo*.
3. Cổng phải xanh trước khi nói tới chất lượng: `make test` (13 cổng) + `tests/run_parity.sh` +
   `scripts/dpcheck.py`.
4. Chất lượng = **điểm 500 câu** trên kernel chấm riêng (đính output kernel train bằng
   `--kernel-source`, chấm trên card số 1), so với reference **118/500** ở **cùng số token** —
   không phải loss curve.
5. Log cào về `runs/`; README viết lại theo **trạng thái hiện tại** (thay vì đặt song song cái đã
   bãi bỏ); và mỗi `[missing]` trong `print_plan()` đổi thành `[built]` ngay khi xong việc đó.

## 8. Cái tôi KHÔNG đề xuất, và vì sao

- **bf16 trên T4**: sm_75 không có tensor core bf16; chính engine đã từ chối và ép fp32. Trên
  Ampere/Hopper thì bf16 là lựa chọn đúng — nhưng đó là máy khác, không phải máy này.
- **Nới `world=2` bằng `/dev/shm` to hơn**: `shm_mb=512` đã được đo là **không có tác dụng** vì
  `SCRATCH_ELEMS` (16 MB device scratch) kẹp `plan_window()`; và ở 13 B thì cả transport sai thứ tự
  độ lớn (§D4).
- **CUDA graph / multi-stream bừa bãi**: README ghi rõ "không có CUDA graph". Với arena
  split+coalesce và allocator đang hit 100% cache, graph capture đổi một cơ chế invalidation phức
  tạp lấy một khoản nhỏ hơn nhiều so với A2+A3.
- **Giảm `muon_ns_steps` để lấy tốc độ**: đã đo (3 vòng = 184,2 ms so với 5 vòng 293,5 ms) và
  reference dùng 5. Đây là trade **thuật toán**, không phải tối ưu, và nó đổi cái nhãn của run.
- **Ép/clamp `exit_tokens`**: bản vá hiện tại *cảnh báo* chứ không clamp, và lý do là chính đáng —
  một phiên của một kế hoạch nhiều phiên là trường hợp hợp lệ duy nhất mà đích nằm ngoài process.
  Đừng đổi.

## 9. Files sẽ chạm tới

`src/core.cu` (math mode, flat buffer, vector kernel) · `src/ops.cu` (atomic → block-partial, cache
ternary, CE) · `src/wkv7.cu` (chunk-parallel + đo spill) · `src/model.cu` (init device, đơn vị
checkpoint) · `src/adamw.cu` + `src/muon.cu` (flat, batched NS, int8 path) · `src/ddp.cu/.h`
(ZeRO-2, `world=2`, transport) · `src/data.cu` (~đã xong: `.dsam` + guard; đường synthetic vẫn O(số bước)~) ·
`src/train.cu` (sync: readback loss ~đã làm, không ăn; còn `gsq()`; `plan`
khả thi; guard `sow-final`) · `Makefile` (`--ptxas-options=-v`) · `tests/` (gate cho C1 và B1) ·
`scripts/kaggle_push.py` (arm A/B mới) · `README.md` + `runs/`.

---

## 10. Số đo khi thực hiện ba việc đầu (A1 · C3 · A2) — 03/11, 1× RTX 3060 12 GB

Log nguyên văn: **`runs/local-plan3-3060.log`**. Hai binary trong **cùng một session**:
`sow_train_base` = HEAD `48fd1d8` (không sửa gì), `sow_train_opt` = +A2 +C3a +C3b.
Corpus thật `2.0/sow-math/data_pkg/math_add8m.bin` (277,5 MB), `seed=42`, `data_warm=2` cho **mọi**
nhánh để loại nhiễu page-fault khỏi phép so sánh.

### 10.1 A1 — V=65536 so với V=221 ở **đúng shape deploy** (`mb=2 ctx=1024 accum=3 ckpt=1`)

| shape | kt/s | ms/bước | `peak` | `vram` | `graph` | params |
|---|---|---|---|---|---|---|
| `V=65536` | **3,95** | 1554,3 | 4,77 GB | 5,07 GB | 2,85 GB | 191.084.544 |
| `V=221` | **5,10** | 1205,3 | 2,61 GB | 2,89 GB | 1,35 GB | 90.760.704 |
| Δ | **+29,1 %** | **−22,5 %** | **−45,3 %** | −2,18 GB | −1,50 GB | −52,5 % |

*Một lượt đo độc lập trước đó cho 3,94 → 5,12 (**+30,0 %**); hai lượt khớp nhau trong ±1 điểm.*
*Ăn khớp với bảng `accum=1` đã có trong README §D (+29…+37 %): `accum` không phải biến của khoản này.*
`graph` giảm **đúng 1,50 GB** = `16 B × 100.323.840` param bỏ đi, và `peak` giảm nhiều hơn thế vì
bỏ luôn các buffer `[ce_chunk × V]`.

### 10.2 ctx_len 10240 — **lần đầu có số đo trên máy này** (`mb=1 accum=3 ce_chunk=256 V=65536`)

| nhánh | kt/s | ms/bước | `peak` | `vram` | `graph` |
|---|---|---|---|---|---|
| base rep1 | 3,68 | 8357,7 | **9,28 GB** | 9,95 GB | 2,85 GB |
| base rep2 | 3,67 | 8365,8 | 9,28 GB | 9,95 GB | 2,85 GB |
| opt rep1 | 3,67 | 8374,8 | 9,28 GB | 9,95 GB | 2,85 GB |
| opt rep2 | 3,66 | 8388,5 | 9,28 GB | 9,95 GB | 2,85 GB |

Ba điều rút ra, và một điều **sửa lại §C2**:
- Model 191 M **sống được ở ctx 10240 trên card 12 GB** với `grad_ckpt=1` (9,28 / 12 GB), và chỉ mất
  **−6,6 % kt/s** so với ctx 1024 (3,94 → 3,68) dù token/micro-batch gấp 10. Linear-recurrence đúng
  là lý do: không có số hạng bình phương theo T.
- `peak` đi từ 4,77 GB (ctx 1024) lên **9,28 GB** (ctx 10240) = **×1,94**, tức activation tăng theo
  T nhưng **không** theo `L` (vì checkpoint theo block). Con số này **đo ở D=768**, không phải
  D=4736, nên nó chưa phải ô 8,9 GB của §C2 — ô đó vẫn là **tính, chưa đo**.
- `ce_chunk=256` là thứ cho phép chạy tới 10240; với 512 thì không đủ chỗ (xem §C2 mục 4).

### 10.3 A2 — bỏ readback chặn: **số học không đổi, tốc độ không tăng**

Bốn cặp **cùng session, cùng seed** (mỗi cặp một hình, chỉ khác binary). `ms/bước` nhỏ hơn = tốt hơn:

| cặp | `base` ms/bước | `opt` ms/bước | Δ |
|---|---|---|---|
| ctx 1024, `V=65536` (log §1) | **1554,3** | 1562,8 | **−0,55 %** |
| ctx 1024, `V=221` (log §1) | **1205,3** | 1208,3 | **−0,25 %** |
| ctx 10240, `V=65536` (log §4, 2 lượt/nhánh) | **8357,7 / 8365,8** | 8374,8 / 8388,5 | **−0,24 %** |
| `world=2` trên 1 card (log, regime host-contended) | **4154,2** | 4177,3 | **−0,56 %** |

**Bốn cặp, bốn lần cùng dấu âm** ⇒ A2 không phải "trung tính trong nhiễu": nó **chậm hơn một chút**
ở mọi shape đã đo, với độ lớn ~0,2–0,6 % (nằm trong biên dao động run-to-run của cùng binary,
nhưng không đổi dấu). Lý do hợp lý: host chạy sớm hơn để enqueue micro-batch kế, nên bản upload H2D
của `embed` xếp xen vào lúc backward còn chạy và **tranh băng thông** với chính backward đó.

**Số học:** 20 bước liên tiếp (log §2) — loss in ra **giống hệt từng chữ số ở cả 20 bước**
(11.2287, 7.8285, 6.7732, 5.5741 … 3.4620), `gnorm` bước 1–5 giống hệt, bước 3 lệch ở chữ số thứ 7
(851.558 vs 851.559) = đúng tầm nhiễu `atomicAdd`. `dpcheck` sau khi sửa: grads **2,086e-07** trong
sàn **2,384e-07**, weights **1,164e-10 = đúng sàn** ⇒ "world=2 matches world=1".

**Vì sao không nhanh hơn** — bảng `phases=1` (ctx 1024, host/gpu ms mỗi bước) nói thẳng:

| pha | base host/gpu | opt host/gpu | chuyện gì xảy ra |
|---|---|---|---|
| `fwd` | **583,8** / 386,6 | **282,4** / 388,2 | host không còn chờ trong fwd (−301 ms) |
| `bwd` | 853,3 / 1147,1 | **1258,8** / 1151,4 | chỗ chờ **chuyển sang bwd** (+405 ms) |
| `norm` | **101,7** / 3,6 | **3,6** / 3,6 | queue đã cạn từ trước, `gsq()` không còn chờ (−98 ms) |
| accounted | 1557,1 of 1557,2 = **100 %** | 1563,0 of 1563,0 = **100 %** | bước **không ngắn ra** |

⇒ **Kết luận của A2: nó là một phép đổi nhãn cột, không phải một phép tối ưu** — giống hệt kết luận
đã ghi cho `pin_h2d` (README §C bước 2b). Cái chờ không biến mất vì card đã bão hoà: hàng đợi vẫn
phải cạn tại `AdamW::gsq()`/`share_norm()` mỗi bước, dù ta đọc loss ở đâu.
**Giữ code** (bit-trung tính, và nó bỏ đúng 2 lần cạn pipeline mỗi bước ở `accum=3`), nhưng
**không được ghi là "tăng tốc"** ở đâu cả. Việc còn lại để cái chờ đó biến mất thật là bỏ luôn
`gsq()` đọc về host (giữ `gscale` trên device) — chưa làm, vì nó đổi cách in cột `gnorm`.

### 10.4 C3a — vị trí sampler thành **state** (`.dsam`), không còn đi bộ

| cái | số |
|---|---|
| file `.dsam` cho 1000 bước | **6.442 B** (~6 KB, gồm 624 word mt19937_64 + counter) |
| resume ở ctx=10240, `step0=1000`: base (replay) | wall **0,52 s** |
| resume cùng lệnh: opt (restore) | wall **0,43 s** |
| cổng `[stream/real]` sau khi sửa | **worst rel 1,28e-06** — PASS, "sampler via restored .dsam" |
| nhánh fallback (xoá `.dsam`) | in `sampler walked 4 windows forward ... so the stream is REPLAYED` — **vẫn đúng** |

**Bản PLAN trước đã sai ở đây, và số đo bắt được:** `advance()` trên đường **corpus** chỉ rút **`B`
offset mỗi lần gọi `sample()`**, không phải `B·T`. Vì vậy chi phí thật của một resume 8.800 bước ở
ctx 10240 là:

| đường | số draw cho `8800 × accum=3 × B=2` | chi phí |
|---|---|---|
| **corpus** (`data=` có file) | **52.800** draw | **< 1 ms** — chưa đo trực tiếp ở cỡ này, nhưng 10,24 triệu draw đo ở 0,09 s nên cỡ 5 vạn draw là không đáng kể |
| **synthetic** (không corpus) | **540.700.000** draw | **~4,8 s** — **tính** từ tốc độ đo được 113 triệu draw/s, **không đo** |

⇒ Lý do thật để có `.dsam` **không phải** "cứu resume khỏi chết", mà là: (1) vị trí là **state** nên
đúng tuyệt đối, không phụ thuộc lệnh resume có cùng `B`/`T` hay `accum` không; (2) đường synthetic
khỏi trả O(số bước); (3) nó khiến cái position trở thành một thứ **đọc được và guard được** —
`load_state` từ chối rc=2 khi `seed`/`ntok`/`vocab`/`world`/`rank`/`synthetic` lệch, tức là chặn đúng
cái ô mà README §A từng ghi còn mở ("một resume *sai* `seed` sẽ âm thầm đổi dòng dữ liệu mà không
lệch khỏi checkpoint nào cả").

### 10.5 C3b — checkpoint ghi theo stream (bỏ buffer cả leaf)

Lần đo đầu trên ext4 **không đứng**: `opt` có lượt ra 12,60 s trong khi lượt đầu là 6,42 s, vì
writeback của đĩa xen vào giữa các lần ghi liên tiếp 1,39 GB. ⇒ Đo lại **cách ly khỏi đĩa**: ghi vào
`/dev/shm` (tmpfs), **một save mỗi lượt chạy**, hai nhánh **so-le nhau**, và trừ đi lượt không save
cùng hình. Log §8 của `runs/local-plan3-3060.log`.

| lượt | `base` se=0 | `base` se=3 | save | `opt` se=0 | `opt` se=3 | save |
|---|---|---|---|---|---|---|
| rep1 | 5,42* | 5,39* | —* | 3,80 | 4,65 | **0,85 s** |
| rep2 | 3,99 | 5,43 | **1,44 s** | 3,82 | 4,62 | **0,80 s** |
| rep3 | 3,98 | 5,38 | **1,40 s** | 3,82 | 4,65 | **0,83 s** |

\* rep1 `base` là lượt nguội nên bỏ; hai lượt còn lại lặp lại tới ±0,03 s.

| cái | `base` | `opt` | Δ |
|---|---|---|---|
| thời gian một checkpoint 1,39 GB | **1,42 s** | **0,83 s** | **−41,5 %** |
| throughput phía engine | 0,98 GB/s | **1,67 GB/s** | ×1,7 |
| dao động giữa các lượt | ±0,02 s | ±0,005 s | ổn định hơn ~4× |
| `maxRSS` | 782 MB | 782 MB | **không đổi** |

Ba kết luận, kèm hai chỗ phải đọc thận trọng:

- **Mua thời gian, không mua RAM host.** `maxRSS` không đổi vì ngưỡng RAM ở shape này bị chiếm bởi
  buffer init của `Model::build()` (leaf `head` 201 MB), **không phải** bởi `write_leaf`. Ô RAM host
  của 13B vẫn là việc của §D5 (init trên device).
- `save_every=3` và `save_every=0` **khác nhau đúng một lần save** (cả hai lượt đều kết thúc bằng
  `sow-final.pt`), nên phép trừ ở trên là sạch.
- **Không được** suy ra "A2 nhanh hơn" từ cột `se=0`: nó lệch −0,17 s giữa hai binary nhưng **nhiễm
  cả C3b** (cột đó cũng chứa một lần save `sow-final` với tốc độ khác nhau ~0,45 s). Cắt trừ hai
  khoản thì phần train của `opt` thậm chí **chậm hơn nhẹ**, khớp với chiều −0,2…−0,5 % đã đo ở
  §10.3. Chiếu ra 13B: ~30 s so với ~48 s mỗi lần save — **tỉ lệ, chưa đo**.

### 10.6 Cổng test sau ba sửa đổi

`make test` → **RC=0**, **10 cổng PASS**: `gradcheck` **ALL GREEN 0 fail** (kể cả họ `recurrence` và
`matmul`, tức đường CE/GEMM tôi sửa không động vào gradient), `ckpt_equiv`, `muon_check`,
`muon_resume` (kèm `[stream/real]` trên corpus thật), `muon_dp`, `phases`, `lr_schedule`,
`dp_overlap`, `dp_teardown`, `vocab_map` **36 checks / 0 fail**.
`dpcheck` (4 run: 2× `world=1` lấy sàn, 2× `world=2`): **xanh**, grads 2,086e-07 trong sàn 2,384e-07.

**Một cổng đã phải sửa vì chính thay đổi này**: `tests/muon_resume.py` `[stream/real]` đòi đúng chuỗi
`"sampler walked"`, nên nó **FAIL giả** khi cơ chế mới in `"sampler position restored"` — trong khi
bất biến nó bảo vệ (split = unbroken) đang đạt 1,28e-06.Gate giờ nhận **cả hai cơ chế** và chỉ FAIL
nếu **không có cơ chế nào** (tức re-seed âm thầm) hoặc rel-diff vượt 1e-4.

### 10.7 Ba việc đã đóng, và cái còn mở

| việc | trạng thái | ghi chú |
|---|---|---|
| **A1** | **đóng ở tốc độ, chưa đóng ở chất lượng trên máy này** | +30 % kt/s / −45 % peak đo thật trên 3060 ở shape deploy; **T4 đã có số** (+34,3 % và 118/500, README §D) |
| **C3a** | **đóng** | `.dsam` + guard rc=2; fallback replay còn nguyên và vẫn đúng |
| **C3b** | **đóng** | −37 % thời gian save; peak RSS không đổi (đúng như đo) |
| **A2** | **đóng với kết luận ÂM** | số học không đổi, bước không ngắn ra (−0,24…−0,56 %); giữ code, không ghi là speed win |
| còn mở | `gsq()`/`share_norm()` vẫn đọc về host mỗi bước | đây mới là cái chờ cuối cùng của một bước |
| còn mở | §C2 (8,9 GB/block ở 13B) và §D0 (giờ/epoch) vẫn là **tính** | cần `plan=1` bản mới (D5) để thành số đo |

**Chưa commit.** Code đã sửa: `src/data.h` `src/data.cu` `src/model.cu` `src/ops.cu` `src/train.cu`
`tests/muon_resume.py`. Cần bạn xác nhận để commit + push (và đổi `[missing]`→`[built]` trong
`print_plan()` nếu muốn đồng bộ README).
