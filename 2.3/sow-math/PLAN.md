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
- **ctx_len 10240**: hai wall — kernel WKV7 thuần tuần tự theo T với `grid(H, B)` (24 block ở shape
  deployed = 0,80 block/SM trên 30 SM của 3060, **0,60** trên 40 SM của T4 — số đo `[occ]` 07/11) và
  `atomicAdd` per-element cho grad của LN/GN/r_k/k_a, scale theo B·T.
- **4B–13B**: không phải vấn đề code. **Là vấn đề phần cứng.** §5 nói rõ bằng phép tính, và phép
  tính đó tái lập đúng số đã đo nên tin được.
- **Nhưng ba ô số của §5/C2 đã bị sửa bằng đo thật** (§11): câu hỏi "**2× T4 train được 13B @ ctx
  10240 không?**" trả lời là **KHÔNG với chính plan này**, và lý do mạnh hơn bản trước một bậc —
  không chỉ thiếu tốc độ mà thiếu **~12× bộ nhớ** (42,6 GiB *riêng activation* cho một micro-batch
  trên một rank, §11.2), và `world=2` **không mua được byte nào** trong khoản đó vì DP nhân bản
  weight+grad (§11.4). Trần đã đo của máy này ở ctx 10240 là **0,65 B** (§11.5/12.1 hàng S0).
- **Và câu hỏi tiếp theo — "làm gì thì được" — có đáp án ở §12**, kết luận ngược một phần §11: với
  năm đòn *đồng thời* (int8 master + grad stream + Adafactor factored + weight-shard ×2 + checkpoint
  per-op) thì **13B @ ctx 6144 xuống 11,5 GiB/rank và VỪA 2× T4 về byte** (12.1 S4); **ctx 10240 cần
  thêm ~6u nữa ở α** (hàng S4b, 12,2) vì bản thân P2b chỉ đưa nó về **14,1** — đúng trần, không còn
  margin. Cái giá: P3 là
  viết lại storage + backward + optimizer (tức 118/500 không còn là reference), và tường thời gian
  **không** bị đòn nào xoá: 30 ngày/epoch fp32, ~7 ngày fp16 (12.3).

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

- `src/wkv7.cu:129,135`: `dim3 grid(H, B), blk(64)` — **grid chỉ phụ thuộc (H, B)**, L và T là vòng lặp
  bên trong, nên số block chạy đồng thời của cả mô hình là `H·B`: không đổi theo ctx, và **không đổi
  theo L**. Shape deployed `B=2, C=768 ⇒ H=12` ⇒ 24 block; 13 B `H=74, B=1` ⇒ 74 block. Mỗi block chạy
  `for t = 0..T-1` thuần tuần tự với 2 `__syncthreads()` **mỗi bước thời gian** ⇒ ctx 10240 = 20.480
  barrier mỗi block. Đây là lý do recurrence là 18% ở ctx ngắn và sẽ là 60%+ ở ctx dài.
- **Đo rồi, không phỏng đoán nữa** — `make PTXASV=1` cho bảng ptxas và `--set occ=1` cho `[occ]` (hỏi
  driver bằng `cudaOccupancyMaxActiveBlocksPerMultiprocessor`), T4, `N=64, CHUNK=16`,
  [`runs/kaggle-occ-g0-t4.log`](runs/kaggle-occ-g0-t4.log):

  | kernel | reg/thread | spill (ptxas) | local/thread (driver) | smem/block | block resident/SM |
  |---|---|---|---|---|---|
  | `wkv7_fwd<64,16>` | **102** | 0 B store / 0 B load | **0 B** | 1280 B | **8** |
  | `wkv7_bwd<64,16>` | **255** | 256 B store / 128 B load, 128 B stack | **128 B** | 2304 B | **4** |

  Card là **Tesla T4 40 SM** (cc 7.5; 1024 thread/SM, 16 block/SM, 65536 reg/SM, 65536 B smem/SM) — con
  số "30 SM" bản nháp trước là sai, và sửa nó làm bức tranh *tệ hơn*: 24 block / 40 SM = **0,60 block/SM
  = 1,2 warp/SM ≈ 3,7 % số thread máy đưa ra được**; 13 B 74 block = 1,85 block/SM ≈ 11,5 %. Hai hệ quả:
  - "192+ register/thread với block đúng 64 thread ⇒ gần như chắc chắn spill local memory" **đúng một
    nửa**: chỉ backward spill (255 reg, 128 B local/thread); **forward 102 reg và không spill byte nào** —
    `float state[N]` 64 reg của `src/wkv7.cu:14` cộng dồn lại thành 102, không phải 192+. Cái giá 18 %
    của recurrence vì thế không phải local-memory bandwidth phía forward; nó là **độ dài chuỗi phụ thuộc**.
  - Ở shape deploy **không có nghẽn tài nguyên per-SM**: cap resident 8 (fwd) / 4 (bwd) block/SM lớn hơn
    0,60 rất nhiều. Nghẽn là **số block** — `H·B` quá nhỏ so với máy, và tăng L hay tăng T đều không
    tạo thêm block nào. Đúng là cái việc trung tâm của gói C bên dưới: thêm trục song song theo T.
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
| một tensor `[B,T,C]` | 194 MB = **0,181 GiB** | đơn vị tính của các dòng dưới |
| I/O của recurrence (6 vào + 6 grad + y + sa) | **~2,7 GB** | `src/ops.cu:366-367` cấp đủ 6 tensor grad |
| `s_` chunk states | **0,78 GB** | N×N cứ mỗi 16 bước |
| phần còn lại của một block (~16 tensor) | ~3,1 GB | time_shift, LoRA, norms |
| FFN `[B,T,4C]` × 3 | ~2,3 GB | `ffn_ratio=4` |
| **`ck_b` — một boundary `[B,T,C]` cho MỖI block, và grad của nó** | **8,7 GiB value + 8,7 GiB grad = 17,4 GiB** ở L=48 *(ĐO, Δ`peak`/layer = 5,83 u)* | `src/model.cu:216-218`, leaf nên `~Tensor` chỉ chạy ở `ckpt_release()` `:286` — **cả hai nửa**. ✅ **P0-c đã cắt nửa grad** (trao tay thay vì copy): còn **8,7 GiB**, Δ/layer **4,83 u**, `tests/ckpt_peak.py`. Bản trước đổ cho `out->grad` `:273-277` — sai cơ chế: buffer đó bị `arena_free_after()` giải phóng ngay trong iteration |
| Muon scratch `sc_u/sc_w/sc_b/sc_a` | **1,1 GiB/rank** | `src/muon.cu:144-148`, `cudaMalloc` thẳng, nằm ngoài arena (3 × `4C²` + `C²`) |
| **cộng một block live, `grad_ckpt=1`** | ~~≈ 8,9 GB~~ → **33,4 GiB (ĐO, xem §11.2)** | **per micro-batch, per rank** — cộng 8,7 GiB boundary (trước P0-c là 17,4) ⇒ **41,7 GiB** theo `plan=1` |

> **Ô 8,9 GB ở trên là TÍNH và nó thấp đi ~3,8×.** Hệ số thật **ĐO** được là **185–190 tensor
> `[B,T,C]` cho MỘT block live** (fwd + grad của mọi node chưa được giải phóng), không phải ~46.
> Ở C=4736 / B=1 / T=10240 một tensor `[B,T,C]` = 0,181 GiB ⇒ **một block = ~33,4 GiB**. Phép đo,
> đơn vị (GiB, không phải GB) và cách kiểm lại số 9,28 đã ghi ở §10.2: **§11.2**.
> Hệ quả trực tiếp: mục 2 bên dưới (hứa "8,9 → ~5 GB") là sai thước — chia block thành 3 segment chỉ
> xuống được ~11 GiB, và **17,4 GiB boundary + grad của nó (§11.2 điều 2) thì không chia được bằng
> cách đó**. Nó đã thành đòn 5 ở dưới. **P0-c: một nửa đã mất thật** — còn 8,7 GiB value, và nửa
còn lại đúng là thứ P1 offload xuống host.

Năm đòn, xếp theo hiệu quả / độ chắc chắn:

1. **`s_` interval** 16 → 128 (lưu state mỗi 128 bước, recompute bên trong 8 chunk): −0,68 GB, chỉ
   đổi *chỗ* recompute, **không đổi số học**.
2. **Checkpoint dưới mức block**: đơn vị hiện tại là *cả block* (vòng `for i` trong `Model::forward`,
   `src/model.cu:210-221`); tách attention | FFN | recurrence. ~~peak mỗi block live 8,9 → ~5 GB~~ —
   **thước thật là 33,4 GiB → ~11 GiB** (hệ số 185u xuống ~60–90u, §11.2 điều 1), và nó **không** chạm
   được 17,4 GiB của đòn 5.
3. **fp16 cho các tensor I/O của recurrence**: −50%, nhưng phải có fp32 ở đúng chỗ overflow (B4).
4. **`ce_chunk`**: với V=221 (A1) mục này gần như biến mất; với V=65536 nó là
   `ce_chunk × V × 4 × ~16 buffer` = 512 × 65536 × 4 × 16 = **2,1 GB**. Một lý do nữa cho A1.
5. **`ck_b` boundary + grad của nó** (§11.7-2): **17,4 GiB** ở 13B/ctx 10240, nằm
   ngoài vòng `arena_free_after` nên **mọi** phép chia nhỏ block đều bỏ sót nó. Đây là đòn hiệu quả
   nhất của cả gói C, và nó chưa từng xuất hiện trong PLAN trước §11.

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

**Bộ nhớ** (B/param, rồi tổng GB cho model — bảng này theo **GB thập phân** `B·param`, còn mọi số
*đo* ở §11 đều theo **GiB** vì `gb_from_bytes` chia cho 2³⁰, `src/train.cu:51`):

| recipe | B/param | 4B | 7B | 13B |
|---|---|---|---|---|
| fp32 AdamW, `world=1` | 16 | 64 GB | 112 GB | 208 GB |
| + ZeRO-1, 2 rank (hiện tại) | 12 | 48 GB | 84 GB | 156 GB |
| + ZeRO-2 (shard grad), 8 rank | 5,5 | 22 GB | 38,5 GB | **71,5 GB** |
| **v3 storage** (int8 master + Adafactor factored, **không lưu grad**), 1 card | **~1,2** | 4,8 GB | 8,4 GB | **~15,6 GB** |
| **v3 storage × 2 rank — MỖI rank vẫn giữ ĐẦY ĐỦ weight** | **~1,2 ×2** | **4,8 GB/rank** | 8,4 GB/rank | **15,6 GB/rank** |

> Hai hàng cuối **không cùng một thước**, và đó là chỗ bản trước của PLAN này sai có hệ thống: cột
> "B/param" của hàng v3 là **tổng cho cả model**, còn `world=2` là **data parallel** — ZeRO-1/ZeRO-2
> shard *state* và *grad*, **không shard weight**. Mỗi rank vẫn phải cầm toàn bộ ma trận để forward.
> Vì thế 15,6 GB **là con số của MỘT card**, và ở `world=2` nó là **15,6 GB trên MỖI card 16 GB** —
> tức vừa đúng mức "vừa" với zero byte cho activation. Xem §11.4: muốn xuống dưới phải có
> **weight-sharding (FSDP) hoặc pipeline split theo block**, hai thứ chưa có ở bất kỳ gói nào.

**Đọc lại ba kết luận của hàng cuối, theo thứ tự đáng tin:**

- ~~**13B về weight+state là VỪA một card 16–24 GB.**~~ — **Đúng với thiết kế v3 trên MỘT card,
  SAI với 2.2 ở `world=2`**, và 2.2 **không có** con đường đó: nó không có master int8
  (`src/ops.cu:208` đọc fp32 `W->d` và requant mỗi lần đi qua). Số của 2.2 hôm nay: **49,5 GiB weight
  fp32 + 49,5 GiB grad fp32 cho MỖI rank** ở shape L48/D4736 (13,29 B × 4 B).
  Và "đã có lời giải trong repo từ trước" là **không đúng** — §11.3 đã kiểm: `2.0/sow-math-c`
  **không có backward**.
- Cái **không** vừa là **activation của ctx 10240**: §C2 tính ~8,9 GB *cho một block live* — **số đo
  thật là 33,4 GiB** (§11.2), cộng 8,7 GiB boundary `ck_b` + 8,7 GiB grad của nó ⇒ **42,6 GiB transient
  cho MỘT micro-batch trên MỘT rank**. ⇒ **13B @ ctx 10240 cần ~168 GiB/card** (§11.4), không phải
  24–40 GB.
- Và cái **không có lời giải nào cả** là **tính toán**: hàng fp32 của bảng trên.
  ⇒ Kết luận đúng phải nói cả hai vế: **13B trên 2× T4 bị bởi TỐC ĐỘ (30–60 ngày/epoch) VÀ bị bởi
  BỘ NHỚ (~12×) ở cả ctx 10240 lẫn ctx ngắn.** Bản trước chỉ kết án một vế.

**Kết luận phải ghi rõ, và nó không dễ nghe:**

- 2× T4 chỉ với **~0,4 B** là một epoch trọn nằm trong một phiên. Con số đó khớp 191 M @ 10,4 h.
- ~~**4B trên 2× T4: bộ nhớ không còn là vấn đề.**~~ — **SAI, và nó sai vì hai ô đều thấp.** (a) 4,8 GB
  là state của **một card**, ở `world=2` mỗi rank cầm **đủ 4,8 GB weight+state**; (b) "activation ctx
  10240 ~8,9 GB/block" là số TÍNH — đo ở L48/D4736 nó là **33,4 GiB**, và ở D3200 (shape 4B) là
  **185 × B·T·C × 4 = 22,6 GiB cho MỘT block**. ⇒ **4B @ ctx 10240 trên 2× T4 bất khả về bộ nhớ
  *với nguyên trạng*** — trần nguyên trạng là 0,65 B (12.1 S0). Sau P0–P2 nó lên **1,34 B**, vẫn chưa
  tới 4B; chỉ từ **S3** (int8 + grad stream, §12.2) trần mới vượt cỡ. Trần thật của máy này ở ctx
  10240, B=1, với những gì đã built: **0,65 B** (§11.5/12.1). 4B chỉ *vừa bộ nhớ* ở ctx ngắn và với
  nguyên gói P3 + weight-sharding.
- 7B–13B cần **≥4 card A100-class hoặc 8× L4** cho **tốc độ**, và cần **~168 GiB/card** (không phải
  24–40) cho **13B ở ctx 10240** — hoặc ctx phải nhỏ đi. Engine 2.2 phải làm được cả hai vế
  (D2–D5), nhưng phần cứng là một phần của đề bài — không phải thứ một knob bộ nhớ nào xoá được.

### D1. Shape đích

`head_size=64` là giá trị duy nhất được compile và `n_embd % head_size == 0` bị chặn ở
`src/train.cu:447`. Công thức tham số đã kiểm chứng với repo:
`block = 12·C² + 0,08·C²` ⇒ **P ≈ L · 12,08 · C² + 2·V·C** (khớp 7.534.080/block ở D=768 và khớp
191,08 M tổng ⇒ tin được ở C lớn).

> **Hai chỗ của đoạn trên không nhất quán với nhau, và bảng dưới vì thế thấp dần 2–3 %.**
> 12,08 · 768² = **7,13 M**, không phải 7,534 M mà chính câu này cite là "khớp" — hệ số thật ở
> D=768 là **12,77·C²**. Lý do nó tụt khi C lớn: bốn cặp LoRA có `d = lora_dim(mult,C) =
> round(mult·√C/32)·32` (`src/model.cu:48`) ⇒ chi phí LoRA là `2·C·Σd ≈ 1600·C` ở C=4736 chứ không
> phải `0,08·C²`. Đếm trực tiếp từ `Model::build()` (không phải công thức):
>
> | model | L | D | heads | params ĐẾM TỪ build() | bản trước | weight fp32/rank (GiB) | ternary int8/rank (GiB) |
> |---|---|---|---|---|---|---|---|
> | 4B | 32 | 3200 | 50 | **4,066 B** | 3,96 B | 15,1 | 4,1 |
> | 7B | 32 | 4224 | 66 | **7,055 B** | 6,90 B | 26,2 | 7,1 |
> | 13B | 48 | 4736 | 74 | **13,289 B** | 13,01 B | **49,5** | **13,4** |
> | (13B chẵn hơn) | 40 | 5120 | 80 | 12,943 B | 12,66 B | 48,2 | 13,1 |
>
> `emb`+`head` ở V=221 chỉ còn **0,02 %** ở các cỡ này — đúng như mục dưới nói, và đó là lý do
> Muon bao gần trọn model: **97,2 %** tham số nằm trong 6 ma trận `.weight` mỗi block mà
> `muon_takes()` (`src/muon.cu:13-17`) nhận. CÙNG công thức đó ở V=65536 chỉ còn **44,4 %** — `emb`+`head`
> là một nửa của 191 M param, và `[opt] Muon: 72 matrices = 84934656 params (44%)` là dòng engine tự in
> trong `runs/kaggle-muon-dp-t4.log`. **Đừng mang 97 % sang một hàng V65536.**

| model | L | D | heads | params | matrices Muon takes |
|---|---|---|---|---|---|
| 4B | 32 | 3200 | 50 | **4,07 B** | 96,7 % |
| 7B | 32 | 4224 | 66 | **7,05 B** | 97,1 % |
| 13B | 48 | 4736 | 74 | **13,29 B** | 97,2 % |
| (13B chẵn hơn) | 40 | 5120 | 80 | 12,94 B | 97,2 % |

Bảng này từng ghi 3,96 / 6,90 / **13,01** / 12,66 B — số của bản trước khi `count_params()` đếm thẳng
shape list của `build()`. Bốn con số trên là `plan=1` in tại V=221, và ở shape đo được thật
(L2/D768/V221) nó **bằng từng byte** với dòng `[build] ... 15412224 params` — kể cả cột Muon,
`scripts/memmodel.py::muon_elems` cũng ra cùng tỷ lệ.

> **Một dấu vết không có chỗ nào ghi** (dựng lại 07/11 từ lịch sử log): `tests/dbg_matmul.cu` — file
> TEMP DIAG, **không được git theo dõi, không target nào build, không tài liệu nào cite** — mang tiêu đề
> *"reproduce the partial-write seen in the trainer's LoRA backward"* và chạy với `SOW_POISON=1`. Hoán
> đổi đó không còn ở đâu trong `src/` lẫn các commit. Dựng lại bằng engine hôm nay ở M128/K32/N256:
> `dA [128×32]` và `dB [32×256]` **không còn phần tử NaN nào**. Nhưng bằng chứng đó YẾU hơn cái nó định
> nói: `SOW_POISON` đã bị rút nên một phần tử không ghi giờ đọc lại giá trị cũ của arena chứ không phải
> NaN, và **không arm nào của `gradcheck` đòi mọi phần tử grad được ghi** — `build()` vẫn cấp bốn cặp
> LoRA nên path đó đang chạy mà không có gì canh.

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

### D3. Storage v3 của `2.0/sow-math-c` — **là blueprint, không phải code để copy** (§11.3 đã kiểm: repo đó **không có backward**)

**Việc này đã được thiết kế xong trong repo, ở một nhánh khác.** `../../2.0/sow-math-c/` dựng
 đúng cái đường này và đã có bằng chứng từng phần (M2 forward PASS, M3 optimizer PASS,
**chưa có backward** — trích từ README gốc, dòng 9). Ba món của nó, nguyên văn theo cấu trúc:

> **Đã kiểm lại toàn bộ mục này bằng code (§11.3). Bốn chỗ phải đọc lại:**
> **(1)** `2.0/sow-math-c` **không có README.md** — câu "trích từ README gốc, dòng 9" không có nguồn.
> Nguồn thật của ba cái PASS đó là `2.0/sow-math/V3_TRACKING.md:260-262`.
> **(2)** "chưa có backward" không phải một lỗ hổng nhỏ: `src/forward.c:294` in thẳng
> `forward only — no backward yet`, và `src/main.c:49-54` để chế độ `train` chạy **chính hàm
> forward-only** đó. Không có một bước gradient thật nào từng chạy ở đó.
> **(3)** "Gradient không bao giờ được lưu" (`src/cuda/adafactor.cu:12-14`) là **comment + chữ ký
> API**, không phải hành vi: `sow_adaf_step` chỉ được gọi từ `selftest.cu:203,311` với grad nhân tạo.
> **(4)** Vì thế D3 không phải "mang thiết kế có sẵn sang", mà là **viết lại optimizer + bộ lượng tử
> hoá + đường backward**, với 4 vật cản đã kiểm và đều đánh thẳng vào recipe đã ghi 118/500: master
> int8 cập nhật bằng SR **không có fp32 shadow accumulate** (`adafactor.cu:148-162` — đúng cái bẫy
> "update nhỏ hơn 1 ulp biến mất"), Adafactor ở đó **CÓ weight decay decoupled** (`:135,150`),
> **không có global grad clip** (2.2 chạy `grad_clip=1.0`), và **không có grad accumulation**
> (2.2 chạy `accum=3`). Hai cái sau là bắt buộc phải viết thêm, không phải tuỳ chọn.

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
| 0a | **§11.7-1 `plan=1` thuần host** — bỏ `m.build()` khỏi đường plan (`src/train.cu:624`) | không | không | **thấp** | — | ❌ **chưa làm — chặn mọi ô số của gói D** (§11.1: OOM trước khi in) |
| 0b | **§11.7-2 `ck_b` boundary fp16 / theo slice** + grad của nó (`src/model.cu:216-218/273-277/286`) | không | có (dtype) | trung | — | ✅ **một nửa XONG (P0-c, 04/11)**: grad boundary không còn tích luỹ — 17,4 → 8,7 GiB, Δ/layer 5,83→4,83 u, `tests/ckpt_peak.py`. Nửa còn lại (value) = P1 |
| 1 | **A1** phiên V221 trên 2× T4: tốc độ + **chất lượng 500 câu** (không cần code mới) | không | có (V khác) | thấp | — | ✅ **đã đo** — T4: +34,3 %, 118/500 (README §D); 3060 shape deploy: **+29,1 %** §10.1 |
| 2 | **C3** `.dsam` cho vị trí sampler + ckpt stream | không | không | thấp | — | ✅ **đã làm + đã đo** §10.4/§10.5 (claim "5,2 tỷ draw" trong bản trước là SAI, đã sửa) |
| 3 | **A2** một sync/bước | không | không | thấp | — | ⚠️ **đã làm, kết quả ÂM** — chậm hơn 0,2…0,6 %, giữ code, không ghi là tốc độ (§10.3) |
| 4 | **A4** `float4` elementwise | không | phải bit-identical | thấp | — |
| 5 | **A5** block-partial thay atomic (6 kernel) | không | giữ thứ tự cộng | thấp | — |
| 6 | **A3** flat param buffer | có (kết cấu) | không | trung | 5 |
| 7 | **A6** cache ternary code | không | không | thấp | — |
| 8 | **A7** batch NS | không | thứ tự GEMM đổi | trung | 6 |
| 9 | **C1** chunk-parallel WKV7 (đo spill + occupancy xong 07/11: fwd **không** spill, nên động lực là **0,60–1,85 block/SM**, không phải local memory) | **có** | phải parity từng phần tử | **cao** | — |
| 10 | **B1** `math=tf32/fp16` tường minh | không | **có** | trung | gate 118/500 |
| 11 | **C2** `s_` interval + checkpoint **dưới mức block** (mục 2 phải viết lại: "8,9 → ~5 GB" là thước sai, thật "33,4 GiB → ~11 GiB", §11.7-3) | không | không | thấp | 9 |
| 12 | **D2** ZeRO-2 | có | không | trung | 6 |
| 13 | **D5** init device + `plan` khả thi + guard `sow-final` | không | đổi seed run mới | thấp | — |
| 14 | **D4** NCCL + `world=4/8` | có | dpcheck lại | trung | 12 |
| 15 | **D3** ~~port storage v3~~ → **VIẾT MỚI** (backward int8 + SR có fp32 shadow + grad clip + grad accum, §11.3/§11.7-5) | có | **có** | **rất cao** | 1, 10, 12 |
| 15b | **§11.7-4 D7 weight-sharding (FSDP-like) hoặc split theo block** — không có nó `4·P` weight là trần tuyệt đối của `world=2` | có | có | cao | 15 |
| 16 | **D1** chạy thật L32/D3200 rồi L48/D4736 | — | — | — | tất cả |

Bốn việc đầu **không đổi một bit nào của quỹ đạo** và lấy phần lớn lãi throughput.

**Thứ tự cho riêng mục tiêu 13B là một bảng khác — §12.2 (P0→P4) với bốn cửa no-go ở §12.5**, vì nó
đổi thuật toán *và* số học nên không xếp lẫn vào bảng trên được. Tóm tắt: P0 (máy đo + hoist
grad boundary, 1–2 ngày, không đổi số học) → P1 (`ck_b` offload host, không đổi số học) → P2
(checkpoint per-op, không đổi số học, +30–40 % GEMM) → **cửa G2** → P3 (int8 + grad stream +
Adafactor, **đổi số học**, nhiều tuần) → **cửa G3 = 118/500 có sống không** → P4 (weight-shard).
P0–P2 tự nó đã nâng trần ctx 10240 từ **0,65 B → 1,34 B** (12.1) mà không đánh cược gì về chất lượng;
đó là phần đáng làm trước, kể cả khi 13B cuối cùng không được chốt.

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

`src/core.cu` (math mode, flat buffer, vector kernel; **`host_alloc`/`host_free`/`dev_release` cho P1**) · `src/ops.cu` (atomic → block-partial, cache
ternary, CE) · `src/wkv7.cu` (chunk-parallel; spill + occupancy đã đo 07/11, xem §C1) · `src/model.cu` (init device, đơn vị
checkpoint, **`ck_b` boundary + grad của nó — §11.7-2, ✅ P0-c đã cắt nửa grad**) · `src/adamw.cu` + `src/muon.cu` (flat,
batched NS, int8 path) · `src/ddp.cu/.h`
(ZeRO-2, `world=2`, transport, **weight-sharding/split-theo-block nếu D7 được làm — §11.7-4**) ·
`src/data.cu` (~đã xong: `.dsam` + guard; đường synthetic vẫn O(số bước)~) ·
`src/train.cu` (sync: readback loss ~đã làm, không ăn; còn `gsq()`; `plan` khả thi —
**`src/train.cu:624` là §11.7-1, việc đầu tiên của cả danh sách**; guard `sow-final`) ·
`Makefile` (`--ptxas-options=-v`) · `tests/` (gate cho C1 và B1; **`ckpt_peak.py` + `plan_peak.py` +
`ckpt_offload.py` đã có — ba gate của P0/P1, nối vào `make test`**) ·
`scripts/memmodel.py` (đã có: công thức §12.0 + `--ladder`, spec cho `plan=1`) ·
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
  D=4736, nên nó chưa phải ô 8,9 GB của §C2 — **ô đó đã được đo ở §11.2: 33,4 GiB, gấp ~3,8× số
  §C2 tính** (số 9,28 ở đây chính là cái neo để ngoại suy, và nó khớp trong ±6 %).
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
| còn mở | §C2 (8,9 GB/block ở 13B) **đã thành số đo: 33,4 GiB — xem §11.2**; §D0 (giờ/epoch) vẫn là **tính** | `plan=1` bản mới (D5 / §11.7 mục 1) vẫn cần cho cột thời gian |

**Chưa commit.** Code đã sửa: `src/data.h` `src/data.cu` `src/model.cu` `src/ops.cu` `src/train.cu`
`tests/muon_resume.py`. Cần bạn xác nhận để commit + push (và đổi `[missing]`→`[built]` trong
`print_plan()` nếu muốn đồng bộ README).

---

## 11. Review lại toàn bộ bằng code + số đo, cho câu hỏi "2× T4 có train được 13B @ ctx 10240 không"
— 04/11, 1× RTX 3060 12 GB, binary `build/sow_train` @ HEAD `48fd1d8` + bản vá §10 chưa commit.

**Câu trả lời ngắn: KHÔNG, và nó không chỉ thiếu một knob — thiếu ~12× bộ nhớ và ~7–60× thời gian
(tính theo một phiên Kaggle 11,5 h, §11.6).**
Bản trước của PLAN kết án 13B chỉ về *tốc độ* và tuyên bố bộ nhớ của 13B "đã có lời giải trong repo";
cả hai đều sai. Dưới đây là từng chỗ sai, mỗi chỗ kèm phép đo hoặc `file:line`.

### 11.1 `plan=1` không kế hoạch hoá được bất kỳ shape nào nó không mua nổi — **đo, không suy luận**

`src/train.cu:624`: `if(o.plan && L0){ m.build(); print_plan(o, m); }` — **`build()` cấp phát toàn bộ
weight fp32 trên GPU trước khi in plan**. Chạy đúng câu mà PLAN §D1 kê ra:

```
$ ./build/sow_train plan=1 n_layer=48 n_embd=4736 vocab_size=221 ctx_len=10240 micro_bsz=1 opt=muon
[cuda] alloc 0.084 GB failed (out of memory): asking 0.084 GB, device free 0.066 / 11.631 GB
       engine reserved 11.430 GB = in use 11.344 + idle 0.086 ... 371 blocks out
```
⇒ **0 dòng plan nào được in ra.** `print_plan()` (đang hard-code "4-7B INFEASIBLE",
`src/train.cu:302-305`) chỉ chạy được với shape ≤ ~1 GB weight. D5 đòi biến `plan=1` thành bảng khả
thi, nhưng **D1 của chính PLAN — `plan=1` ở shape 4B/7B/13B — không thể chạy**. Đây là việc rẻ nhất
và chặn nhiều việc nhất trong cả tài liệu: tách `print_plan()` thành thuần host (công thức tham số +
ngân sách), `build()` chỉ khi không phải `plan`. ~15 dòng.

### 11.2 Hệ số activation thật: **~187 tensor `[B,T,C]` cho MỘT block live**, không phải ~46

`plan=1` in ra "activation ~0,07 GB with grad-checkpoint" và tự nhận là *lower bound*; §C2 tính
8,9 GB/block. Đo thật, mỗi nhánh 6 step đã warm, `grad_ckpt=1`, `V=221` để loại chi phí CE, `world=1`,
transient = `peak − graph`:

| L | C | B | T | `peak` | `graph` | transient | hệ số theo `u = B·T·C·4` |
|---|---|---|---|---|---|---|---|
| 2 | 768 | 1 | 1280 | 0,97 | 0,23 | 0,74 GiB | 202 u (u = 3,75 MiB) |
| 2 | 768 | 1 | 2560 | 1,64 | 0,23 | 1,41 GiB | 192 u |
| 2 | 768 | 1 | 5120 | 3,00 | 0,23 | 2,77 GiB | 189 u |
| 2 | 768 | 1 | 10240 | 5,71 | 0,23 | 5,48 GiB | **187 u** |
| 2 | 768 | **2** | 5120 | 5,71 | 0,23 | 5,48 GiB | **187 u** — biến là `B·T`, không phải B hay T riêng |
| 2 | **1024** | 1 | 10240 | 7,74 | 0,41 | 7,33 GiB | **188 u** — không đổi theo C |
| 4 | 768 | 1 | 10240 | 6,05 | 0,45 | — | Δpeak/layer = **0,17 GiB = 5,8 u** |
| 8 | 768 | 1 | 10240 | 6,73 | 0,90 | — | Δpeak/layer = **0,17 GiB = 5,8 u** |

*(Toàn bộ bảng theo **GiB** — đúng thước `engine` in ra: `gb_from_bytes` chia cho 2³⁰,
`src/train.cu:51`. Bản nháp đầu của mục này chia nhầm cho 10⁹ và cho ra 174 u.)*

Bốn điều, và cái thứ ba mới là cái đổi kế hoạch:

1. **Đúng ∝ `B·T`, đúng ∝ `C`, và KHÔNG đổi theo `L`** ⇒ block live là một *hằng số theo shape*,
   đo được **~185–190 đơn vị `[B,T,C]`** (phần dôi ở T nhỏ = chi phí cố định của một step, không
   chia cho `u`). (Cấu trúc `block_forward` chỉ có ~46 tensor fwd; phần còn lại là **grad của mọi node
   chưa được giải phóng** — `n->out->grad` chỉ mất đi khi `Tensor` của nó chết, tức tới tận
   `arena_free_after(mark)` ở `src/model.cu:282`, sau khi cả block đi xong.)
2. **Δpeak/layer = 5,8 u** = 3,8 u static (7,53 M param/layer × 16 B) **+ 1 u `ck_b` + 1 u
   **grad của `ck_b`** (bản đầu đổ cho `out->grad` ở `src/model.cu:273-277` — sai: buffer đó chết ngay
   trong iteration; cái sống suốt step là `ck_b[i]->grad`, vì boundary là leaf)
   ⇒ xác nhận `ck_b` giữ **một tensor `[B,T,C]` cho MỖI block** (`src/model.cu:216-218`, chỉ release
   ở `src/model.cu:286`). Ở L=48/C=4736/T=10240: **8,7 GiB boundary + 8,7 GiB `out->grad` = 17,4 GiB**
   — §C2 không có dòng nào về hai khoản này, và chúng *không* biến mất khi checkpoint mịn hơn.
3. **Kiểm chứng ngược trên chính số của PLAN:** công thức `(185 + L + CE_u)·u + static` cho
   shape deployed của §10.2 (L=12, C=768, B=1, T=10240, V=65536) dự đoán **9,2 ± 0,6 GiB**,
   §10.2 đo **9,28 GiB** ⇒ thước dùng được ở C lớn.
4. ⇒ **`peak/rank ≈ static + (185 + L + CE_u)·B·T·C·4`**. Ở **13B @ ctx 10240, B=1**:
   `(185+48+3) × 0,1807 GiB =` **42,6 GiB thuần activation cho MỘT micro-batch** — `grad_ckpt=1`
   không cứu được, vì nó đã được bật trong mọi phép đo trên. §C2 nói 8,9 GB.

### 11.3 `2.0/sow-math-c` **không có backward** — D3 là "viết mới", không phải "copy"

Đã đọc code thật (không đọc mô tả). `SowQW` int8+scale **có thật** (`include/sow.h:55-59`,
`src/model.c:47-59`) và buffer `codes` dùng chung cho 6 GEMM **có thật** (`src/forward.c:8-12,50,70-72`).
Ba chỗ còn thì không:

| claim trong §D3 | thật |
|---|---|
| "đã có bằng chứng từng phần… trích từ README gốc, dòng 9" | `2.0/sow-math-c` **không có README.md**. Nguồn thật: `2.0/sow-math/V3_TRACKING.md:260-262` |
| "chưa có backward" | `src/forward.c:294` in `forward only — no backward yet`; `src/main.c:49-54` để `train` chạy **chính hàm forward-only** đó; `sow_recurrence_backward` (`recurrence.cu:156`) có mã nhưng **không ai gọi** |
| "Gradient không bao giờ được lưu" (`adafactor.cu:12-14`) | đó là **comment + chữ ký API**. `sow_adaf_step` chỉ được gọi từ `selftest.cu:203,311` với grad nhân tạo — **chưa lần nào bước bằng grad thật** |
| "1,005 B/param" | đúng xu hướng, hơi xấu: chi phí thật `1 + 4/cols` ⇒ **1,0008** ở C=5120 |
| `Adafactor factored + SR` | **có implement**: `sq_row`+`sq_col`, không momentum (`adafactor.cu:171-176`), SR khi ghi int8 (`:152-159`) |

Bốn vật cản port đã kiểm và **cả bốn đều đánh vào recipe đã ghi 118/500**: master int8 cập nhật bằng
SR **không có fp32 shadow accumulate** (`adafactor.cu:148-162` — chính là cái bẫy "update nhỏ hơn
1 ulp biến mất" mà §D3 điểm 4 tự nhắc); Adafactor ở đó **CÓ weight decay decoupled** (`:135,150`,
`wd=0.1` ở `config.c:32`) khác ngữ nghĩa Muon; **không có global grad clip** (`sow.h:114-119`) trong
khi 2.2 chạy `grad_clip=1.0`; **không có grad accumulation** trong khi 2.2 chạy `accum=3`. Cộng thêm:
SR là hash splitmix theo `(step, rows, r0, c)` ⇒ **số học đổi khi đổi `chunk_rows`**, không tái lập
được từ RNG của arena; và `sq_col[cols]` là vector **đầy đủ** nên shard theo cột (ZeRO) không tầm
thường. `src/plan.c` (planner C, chạy **không cần GPU**) mới là món đáng mang sang trước — đúng cái
§D3 điểm 5 đề nghị, và nó khả thi hơn `sow_math_train.py`.

### 11.4 Data parallel **nhân bản weight và grad trên cả hai rank** — không gói nào trong PLAN giải quyết

`AdamW::init` chỉ shard `m,v` (`src/adamw.cu:61-73`); `ddp::gather_weights()` trả đủ master weights
cho cả hai rank; grad fp32 được cấp cho **mọi** leaf trên **mọi** card (`core.cu:293-301`), nên
§D2 mới gọi phần của peer là "byte chết". **Weight thì không chết: nó bắt buộc phải có.** ZeRO-1 **và
ZeRO-2** đều không shard weight. Hệ quả cho 13B, mỗi rank:

| khoản | 13B, fp32, `world=2`, opt=muon | GiB/rank |
|---|---|---|
| master weight | `4·P`, **đầy đủ trên mỗi rank** | **49,5** |
| grad fp32 | `4·P`, đầy đủ trên mỗi rank (D2 cắt được một nửa) | 49,5 |
| Muon momentum + AdamW `m,v` | `4×97,2 %×P ÷ 2` + `8×2,8 %×P ÷ 2` | 24,0 + 1,5 |
| Muon scratch `sc_u/sc_w/sc_b` + `sc_a` | `13·C²` fp32, **`cudaMalloc` thẳng ngoài arena** (`src/muon.cu:144-148`) | **1,1** |
| activation 1 micro-batch @ ctx 10240 | §11.2 (`grad_ckpt=1` đã bật) | **42,6** |
| **tổng** | | **~168 GiB/rank** vs trần **~14** |

§D0 ghi "12 B/param/rank" cho hàng ZeRO-1 — con số đó **đúng cho state và sai cho cả model**, vì nó
tính `4(w)+4(g)+4(state)` = 12 nhưng hàng "v3 storage ~1,2 B/param" thì lại tính **tổng model rồi
chia cho world**. Hai hàng đó không cùng một thước (đã ghi chú ngay ở bảng §D0).

**Chưa mục nào trong bảng này xuất hiện trong §C2 hay §D0**, kể cả hai mục mà PLAN tự nhận là đã
liệt kê đầy đủ. Và mục quan trọng nhất của nó không phải con số: **data parallel không chia
weight**, nên `world=2` **không mua được gì** cho dòng đầu tiên.

### 11.5 Trần thật của 2× T4 — và lý do "thêm một hàng ZeRO" không phải là một knob

Trói buộc `/rank ≤ ~14 GiB`, `B=1`, `grad_ckpt=1`, `V=221`, quét lưới `(L, C)`, **dùng đúng hệ số đã
đo ở §11.2** (không phải số của §C2). Điểm quyết định mà bản trước bỏ qua: **hai rank chỉ chia được
MỘT chiều** — hoặc chia *weight/theo block*, hoặc chia *theo T* (context parallel), không được cả
hai; muốn cả hai là bài toán của **4 card**.

> **§12 đã sửa lại chính nhận định này, và sửa theo hướng có lợi hơn.** "Một chiều" chỉ đúng với hai
> phép chia *song song*; ba đòn còn lại của §12 (grad stream, boundary offload, checkpoint per-op)
> **không phải phép chia** — chúng bỏ byte đi chứ không nhường byte cho rank khác, nên chúng dùng
> đồng thời với weight-shard trên đúng 2 rank được. Vì thế hàng I dưới đây **không** phải lối cụt;
> xem bảng 12.1.

**(a) Trần model ở ctx 10240, `world=2`, mỗi hàng chỉ dùng MỘT phép chia:**

| bậc | những gì phải có | max params | 13B cần GiB/rank |
|---|---|---|---|
| A. **nguyên trạng** (fp32, ZeRO-1+Muon, DP) | — | **0,65 B** | **168** |
| B. A + fp16 cho block live **và** boundary (B4) | kernel + range test | 0,98 B | — |
| C. B + weight-shard ×2 (*không gói nào trong PLAN đề xuất*) | FSDP-like | 1,15 B | — |
| D. **D3-viết-lại**: int8 master + grad stream + Adafactor factored, vẫn DP | backward mới hẳn | 1,66 B | **56,3** |
| E. D + weight-shard ×2 | như C | 1,86 B | 49,6 |
| F. D + **context-parallel T/2** (chính là mục 2 của §C1) | chunk-parallel WKV7 | — | **35,0** |
| G. F + fp16 activation | B4 thật sự chạy được | — | **24,4** |
| H. G + checkpoint **dưới mức block** (segment, `s_` interval) | §C2 mục 1+2 viết lại | — | **19,6** |
| I. H **+ weight-shard ×2** | hai phép chia — **nhưng §12 cho thấy không cần T-split**, nên **2 rank vẫn đủ** | — | **12,9 → và 14,1 ở hàng S4 của 12.1 (α=30: ĐÚNG trần, chưa có margin — ô "vừa" là S4b 12,2)** |

⇒ **Bản này của §11 từng kết luận "hết đường trong nước" — §12 đã phủ nhận đúng một nửa kết luận đó.**
Hàng H vẫn là đáy của *riêng các đòn được kê ở đây*, nhưng nó thiếu ba đòn không phải phép chia
(grad stream, boundary offload, checkpoint per-op), và khi cộng đủ thì **13B @ ctx 10240 xuống
14,1 GiB/rank trên đúng 2 rank** (bảng 12.1 hàng S4 — vừa đủ để *đụng* trần, chưa có margin). Cái còn đúng ở đây: **các hàng D/E/F/G/H giữ
nguyên `4·P` grad fp32 trên card**, và đó mới là khoản sai lớn nhất — không phải weight.
Chiều ngược lại thì hàng dưới đây vẫn đúng nguyên văn: **kể cả ctx 1024**, nếu vẫn giữ int8 master
**nhân bản** trên hai rank thì **13,4 GiB (tern8_bytes ở 13B) một mình weight đã ăn hết card trước
micro-batch đầu tiên** —
đó là lý do S4 (weight-shard) là bắt buộc chứ không phải tuỳ chọn.

**(b) Cùng stack H ở các ctx ngắn hơn, và ở trần model (một phép chia, `world=2`):**

| ctx | max params (bậc A — nguyên trạng) | 13B cần GiB/rank ở bậc A |
|---|---|---|
| 1024 | **1,36 B** | 130 |
| 2048 | ~1,15 B | 134 |
| 4096 | ~0,85 B | ~150 |
| 10240 | **0,65 B** | 168 |

Đọc hai cột cuối cạnh nhau: **`ctx` là một biến của bài toán bộ nhớ, không phải biến độc lập** —
trần model của máy này giảm ~2× từ ctx 1024 lên 10240, và §C2/§D0 của bản trước cộng hai bài toán
này thành độc lập. Hàng số này là **bậc A — nguyên trạng**; §12.1 cho thấy nó dịch lên nhiều lần khi
thêm đòn, nhưng chiều giảm thì vẫn nguyên: **mỗi lần ctx nhân đôi, trần model tụt thêm một bậc**, và
13B chỉ vào được ô ≤14 GiB sau khi *năm* đòn cùng lúc.

### 11.6 Trần thời gian — dùng `P` đo thật, không dùng `P` công thức

`P(13B) = 13,29 B` không phải 13,01 (§D1). `FLOP/token = 6·P = 79,7 GFLOP`. Thước hiệu dụng đã được
chính PLAN kiểm ở 191 M (công thức cho 4,27 kt/s, đo 3,87):

| máy | TF/s | tok/s cho 13,29 B | một epoch 144,95 M token |
|---|---|---|---|
| 2× T4, fp32 (đo thật ở 191 M) | 4,44 | **56** | **30 ngày** |
| 2× T4, fp16 tensor-core nếu B1 đạt ~60% trần lý thuyết | 19,5 | 245 | **6,9 ngày** |
| 2× T4, fp16 + MFU 30% của 130 TF/s (rất lạc quan) | 39 | 489 | **3,4 ngày** |

Đối chiếu trần phiên: README ghi một phiên Kaggle ~**11,5 h dùng được** (`README.md:851`, `:1015`),
và run dài nhất engine từng làm là **7,95 h** (`README.md:1888`). ⇒ trường lạc quan nhất vẫn cần
**~8 phiên nối tiếp** cho MỘT epoch 13B (và mỗi lần resume phải đọc lại 13–49 GB checkpoint, tức
§D5 cũng phải xong). Con số PLAN đưa cho 13B là "~60 ngày" — **quá bi quan ~2× so với chính công
thức của nó**, nhưng kết luận bất khả thì đúng.

### 11.7 Việc phải THÊM vào PLAN (theo thứ tự, kèm chỗ sửa)

1. **`plan=1` thuần host** — `src/train.cu:624` (bỏ `m.build()` khỏi đường plan). Chặn D1/D5/§11.5.
   Làm trước tiên: đây là cái máy đo của cả gói D.
2. **`ck_b` boundary: fp16 hoặc theo slice** — `src/model.cu:216-218/286`, cộng `out->grad` cấp ở
   `src/model.cu:273-277`: **17,4 GiB** ở 13B/ctx10240, miễn nhiễm với checkpoint mịn. Thêm vào §C2
   như đòn số 5 (đòn hiệu quả nhất của cả gói C).
3. **Checkpoint dưới mức block** (mỗi op / mỗi segment, có `s_` interval như §C2 mục 1): hệ số **185u**
   xuống ~60–90u. *(§C2 mục 2 đã viết lại theo thước này ở bản này.)*
4. **Bổ sung §D7: weight sharding (FSDP-like) hoặc split theo block.** Không có nó thì `4·P` weight
   là trần tuyệt đối của `world=2`, và trần model là **1,36 B ở ctx 1024 / 0,65 B ở ctx 10240** (§11.5b).
5. **Viết lại §D3 theo §11.3** — đổi nhãn từ "không phải phát minh lại" thành "backward + optimizer
   int8 + SR có fp32 shadow + grad clip + grad accum: ~một engine mới", và đổi risk/estimate tương
   ứng. Mang `src/plan.c` (planner C, chạy không cần GPU) sang trước.
6. ✅ **Đã đo xong hai thứ mà mục này yêu cầu trước khi code (07/11), và nó bác chính kết luận của bản
   nháp.** `--ptxas-options=-v` (`PTXASV=1`) + occupancy driver-truthful (`[occ]`), trên T4:
   fwd `wkv7_fwd<64,16>` = 102 reg, **0 byte spill**, 8 block resident/SM; bwd = 255 reg, **256 B spill
   store + 128 B load mỗi thread**, 4 block/SM. Và occupancy thì **không** "tốt hơn hẳn shape deploy":
   T4 có **40 SM** chứ không phải 16, nên 74 block ở 13B là **1,85 block/SM = 11,5 % số thread máy đưa
   ra được** (shape deploy: 24 block = 0,60/SM = 3,7 %), trong khi cap của fwd là 8 block/SM = 320 block.
   ⇒ Động lực "#1 chỉ có 24 block" của §C1 **không phải artifact của model nhỏ**; `grid(H,B)` không đổi
   theo L lẫn theo T, nên không rung nào của 12.1 tự hết đói. Việc của C1 vì thế vẫn là **thêm trục
   song song** (chunk-parallel, và hệ quả là context parallel), cộng thêm 20.480 barrier/block theo T —
   hai thứ đó là một, vì chính pass chunk mới là thứ biến T thành block. Chi tiết đã viết lại ở §C1.
7. **Sửa các ô số đã cite trong §D0/§C2/§D1** (đã sửa ở bản này): 8,9 GB → **33,4 GiB**; 24–40 GB/card
   → **12,9–168 GiB/card** tuỳ bậc chia (§11.5); "13B vừa bộ nhớ" → chỉ vừa ở ctx ≤2048 và chỉ sau 3
   việc (5)+(4)+(6); 13,01 B → 13,29 B.
8. **V221 thành mặc định cho 4B+**: `emb`+`head` = 0,02 % ở 13B, Muon bao 97,2 %, và CE ở V=65536 là
   `ce_chunk×V×4×~16` = 2,1 GB **trên mỗi rank**. §A1 đã nói điều này cho shape nhỏ; ở shape lớn nó
   là bắt buộc chứ không phải tối ưu.
9. **Ghi lại hai chỗ §D5 nói quá/nói thiếu** (đã kiểm): (a) host footprint của `build()` **không phải
   52 GB** — mỗi leaf đi qua một `std::vector` cục bộ (`src/model.cu:43-47,121`), peak host ở V221 là
   một leaf `[4C,C]` = **342 MB**; cái thật là **THỜI GIAN**: đo `44 M param/s` ⇒ 13B mất **~5 phút
   CPU** mỗi rank (L12/C768: 2,30 s; L24/C1024: 7,22 s; L48/C1536: 32,65 s). (b) `read_leaf`
   (`src/model.cu:347-356`) **vẫn chưa có trần `numel`** — đúng như D5 nói, và nó vẫn còn mở.

### 11.8 Kết luận cho đúng câu hỏi đã hỏi

> **Đọc cặp với §12.** Bốn gạch dưới mô tả *kế hoạch hiện có*, và chúng đúng như đã đo; §12 chỉ ra con
> đường ngoài kế hoạch đó — **13B @ ctx 6144 vừa 2× T4 về byte (11,5 GiB/rank, 12.1 S4; ctx 10240 thì
> đúng trần ở 14,1 và cần S4b)**, với điều
> kiện phải **viết mới** storage + grad path + checkpoint granularity và đánh đổi optimizer. Nói cách
> khác: câu trả lời cho đề bài *nguyên văn* là "không với plan này"; câu trả lời cho "làm gì thì được"
> là §12, và nó không còn là một knob.

- **13B @ ctx 10240 trên 2× T4: KHÔNG, theo kế hoạch này và theo mọi tổ hợp knob mà kế hoạch này kê.**
  Thiếu **~12× bộ nhớ** (**168 GiB/rank** ở nguyên trạng, §11.4, vs trần **~14 GiB/rank**; và
  **19,6 GiB/rank** ở hàng H — đáy của MỌI tổ hợp một-phép-chia, §11.5) và **~7–60× thời gian**
  (30 ngày fp32 = 62× một phiên 11,5 h; 3,4 ngày ở kịch bản fp16 lạc quan nhất = 7×, §11.6).
- **13B @ ctx 1024–2048 trên 2× T4: vừa bộ nhớ nếu và chỉ nếu** làm xong D3-viết-lại + weight-sharding
  + fp16 GEMM (B1) — và vẫn **3–7 ngày mỗi epoch**, tức không phải chuyện của một máy Kaggle.
- **Máy này, ctx 10240, với những gì đã built hôm nay: 0,65 B** (§11.5 hàng A). Đẩy lên được
  **1,66–1,86 B** (hàng D/E) vẫn chỉ với MỘT phép chia — và cái giá là viết lại cả storage + backward
  (§11.3), không phải bật thêm knob.
- Việc rẻ nhất mà có giá trị nhất của cả bản review này **không liên quan 13B**: đó là mục 1 và 2 của
  §11.7, vì `ck_b` và `plan=1` đang chặn *mọi* phép thử ctx dài ở shape lớn — kể cả 1B.

---

## 12. PLAN để 13B @ ctx 10240 thật sự chạy trên 2× T4 — cái giá, thứ tự, và cửa no-go

§11 kết luận "không". §12 sửa lại một phần kết luận đó: **về byte, 2× T4 không hết đường** — đường
đó tồn tại, nhưng nó đòi **năm đòn đồng thời**, trong đó hai thứ là engine gần như viết mới và một
thứ phụ thuộc một tài nguyên chưa ai đo trên máy T4 (host RAM). Về thời gian thì §11.6 vẫn nguyên
hiệu lực. Mục này viết bằng một công thức đã **kiệu chuẩn lại với bốn phép đo độc lập**, không phải
bằng hy vọng.

### 12.0 Công thức, và sáu điểm kiệu chuẩn

**ĐÃ THI CÔNG (P0).** Công thức này giờ chạy ở hai nơi: `src/train.cu` (`plan=1`, thuần host, từ chối
shape qua `peak=<GiB>`) và `scripts/memmodel.py` (`--calibrate`, `--ladder`, `--shape L C T`).
`tests/plan_peak.py` so hai bên **rung theo rung** và so cả với `[build]` của run thật — đó là thứ giữ
chúng không lệch nhau.

```
peak/rank  =  P·(w + g + s)/(2^30·s_w)          # weight, grad, state — w=4 fp32 | 1 int8
            + (α + L·γ)·B·T·C·4/2^30            # activation: α = block live, γ = boundary/layer
            + (4+2·ffn_ratio)·C²·4/2^30         # Weff của CẢ block (src/ops.cu:395-412) — không co được
            + 3·ce_chunk·V·4/2^30                # CE: lchunk (fwd) + lchunk,gl (bwd)
            + (T/chunk)·H·N²·4/2^30              # s_ chunk states của MỘT block đang replay
```

Bốn hệ số, và **cả bốn đều đo, không cái nào là suy luận**:

* **α = 77,7** (`u = B·T·C·4` là một tensor `[B,T,C]`). **Số này đã đổi hai lần, và lần nào cũng vì
  đọc sai cái mà nó đo.** §11.2 ghi 185–187 (`transient = peak − graph`, binary trước P0-c, gộp luôn
  2·L·u boundary). Bản 12.0 đầu viết **179** và gọi đó là "live set của MỘT block" — tức *values*.
  Probe `SOW_OP_LIVE=1` (`src/model.cu`, in `arena_live`/`arena_peak` theo từng mốc của
  `block_forward`) tách replay một block ra: **63 u values** + **114 u gradient buffer** mà
  `run_walk` cấp cho từng node và *không bao giờ nhả* cho tới teardown của cả block. Nhả đúng lúc
  (mục P2a bên dưới) lấy đi 101 u, và α thành **77,7** — phần còn lại gần như nguyên là *values*, tức
  đúng phần mà checkpoint per-op vẫn còn cắt được. Fit: giá trị nhỏ nhất để **không hàng nào bị
  dự báo thấp** (L=2/4/8/16/24); fit riêng hàng L=2 cho 76,5 và làm hàng L=24 under-predict 0,5 %,
  mà under-predict là hướng để `peak=` duyệt một shape rồi OOM.
* **γ = 1** — từ P0-c, một step chỉ giữ **boundary `ck_b` (value)** cho mỗi layer; gradient của boundary
  được **trao tay** cho block replay thay vì copy sang buffer mới (`src/model.cu` `backward_ckpt`), nên
  nó chết ngay cùng block. `tests/ckpt_peak.py` là gate: Δ`peak`/layer phải bằng Δ`live`/layer + 1,00 u
  (đo: 4,83 vs 3,83; trước P0-c là 5,83 — FAIL; sau P2a **4,90 vs 3,83 = 1,07 u** — vẫn PASS trong
  trần, và 0,07 u/layer đó α hấp thụ chứ không sửa γ, vì γ mang *cơ chế* một-boundary-một-u, đã được
  gate độc lập ở `ckpt_offload` `[drop] = (L−1)u` xác nhận tới từng 0,01 GiB).
* **CE = 3 buffer** — đo bằng cách quét `ce_chunk` ở shape deploy (V=65536, T=10240):
  256 → 512 → 1024 dịch `arena_peak` **+0,19 rồi +0,37 GiB**, tức đúng 3 tensor `[ce_chunk,V]` sống
  đồng thời. Bản nháp của mục này viết `×16`; đó là một hằng số vuốt để bù cho `ce_chunk` sai, và nó
  chỉ tình cờ đúng ở hàng deploy.
* **P** là **đếm chính xác theo shape list của `build()`**, không còn là `12,35·L·C²`:
  `L·[(4+2r)C² + C·(19 + 2·Σd)] + 2VC + 4C` với `d = lora_dim(2.5,2.5,1.7,5.0)`.
  Ba số đã công bố khớp **từng chữ**: L12/C768/V221 = **90.760.704** (2.1 RUNS.md),
  L12/C768/V65536 = **191.084.544** (§1), L48/C4736 = **13,29 B** (§D1), per-block **7.534.848**
  (= "7,53 M param/layer" của §11.2). `s` suy ra từ recipe: `8/world` (adamw),
  `(4·f + 8·(1−f))/world` với `f` = tỉ lệ ma trận Muon lấy (muon), và **Adafactor factored tính theo
  shape list** — ở 13B là **0,0031 B/param**, tức 0,038 GiB cho cả model.

| điểm kiệu chuẩn (`arena_peak`, GiB/rank) | công thức | đo thật (sau P2a) | lệch | đo trước P2a (α=179) |
|---|---|---|---|---|
| L2/C768/V221 T10240 | 2,71 | **2,68** | +1,2 % | 5,68 |
| L4/C768/V221 T10240 | 3,00 | **2,99** | +0,2 % | 5,96 |
| L8/C768/V221 T10240 | 3,56 | **3,56** | +0,1 % | 6,53 |
| L16/C768/V221 T10240 | 4,70 | **4,69** | +0,1 % | 7,66 |
| L24/C768/V221 T10240 | 5,83 | **5,82** | +0,1 % | 8,79 |
| L12/C768/V65536 T10240 `ce_chunk=256` (deploy, §10.2) | 5,81 | **5,68** | +2,2 % | 8,96 |

Bốn hàng giữa khớp **+0,1…+0,2 %**; hai hàng rìa là hai chỗ mô hình *không* tuyến tính theo L (hàng
L=2 bị α đội lên 1,1 u vì fit theo năm hàng chứ không fit riêng nó; hàng deploy lệch **0,13 GiB =
4,4 u** — trước P2a cùng ô đó là −2,1 %, tức **cùng độ lớn, ngược dấu**, nên đây là chỗ `ce_chunk`/`s_`
và phần residual của block tương tác nhau, không phải một hệ số sai). **Không hàng nào under-predict**
là điều kiện của bộ fit, không phải ngẫu nhiên.
Hàng deploy đo lại **trên binary sau P0-c** là 8,96 (trước đó §10.2 ghi 9,28) — và **0,32 GiB mất đi
đúng bằng `L·u`** của gradient boundary. Đó là bằng chứng thứ hai, độc lập với Δ/layer, rằng P0-c đã
làm đúng. Hai điểm suy ra từ công thức, **với α mới 77,7**: 13B@10240 S0 = **148,9** (§11.4 ghi 168 ở
α=185, 12.0 bản đầu ghi 167,2 ở α=179) và trần ctx 10240 = **0,87 B** (§11.5b ghi 0,65; 0,67 ở α=179).
⇒ thước dùng được; ±2 % không đổi kết luận, và G1 (±8 %) là **ĐÃ QUA**.

### 12.1 Thang bậc: thêm từng đòn một, và 13B vừa lúc nào

Ký hiệu: `+` = dưới 14 GiB. Mỗi hàng **gồm luôn** các hàng trên nó. Toàn bộ bảng là output của
`python3 scripts/memmodel.py --ladder`, tái lập được bằng đúng lệnh đó — hoặc bằng `plan=1` với
knob (`gamma=0 alpha=30 adafactor=1 int8_master=1 g_bytes=0 weight_shards=2`), và `tests/plan_peak.py`
buộc hai đường đó cho ra **cùng một số tới 0,01 GiB**.

| bậc | 13B @10240 | @6144 | @4096 | @2048 | trần @10240 | @6144 | @4096 |
|---|---|---|---|---|---|---|---|
| **S0** nguyên trạng (α77,7, γ1, ckpt theo block, DP) | 148,9 | 139,5 | 134,8 | 130,2 | 0,87 B | 1,07 B | 1,19 B |
| **S1** + `ck_b` offload host | 140,4 | 134,4 | 131,4 | 128,5 | 1,17 B | 1,30 B | 1,34 B |
| **S2** + checkpoint **per-op** (α 77,7 → 30) | 131,8 | 129,3 | 128,0 | 126,7 | **1,34 B** | 1,39 B | 1,41 B |
| **S3** + int8 master + grad stream + Adafactor (vẫn DP) | 20,8 | 18,2 | 17,0 | 15,7 | **9,81 B** | 10,99 B | 11,55 B |
| **S4** + **weight-shard ×2** (FSDP-like) | 14,1 | 11,5 + | 10,3 + | 9,0 + | 17,35 B | 20,39 B | 21,92 B |
| S4b  như S4 nhưng α xuống 20 | **12,2 +** | 10,4 + | 9,5 + | 8,6 + | 19,37 B | 21,56 B | 23,02 B |
| **S4c** như S4 nhưng boundary giữ **trên card** (fp16, γ=0,5) | 18,2 | 14,0 | **11,9 +** | 9,8 + | 9,40 B | 13,70 B | 16,82 B |

*S4 vừa bị ô này tự rút lại: bản trước ghi `13,5 +` là tính int8 cho **toàn bộ** master (`w_bytes=1`).
Engine chỉ int8 hoá được các ma trận ternary — `12·C²·L` = **97,2 %** tham số ở 13B, và 2,8 % còn lại
(vectors, bốn cặp LoRA, emb+head) vẫn 4 B/param — nên mỗi hàng int8 đắt hơn đúng `0,028·P·3 B` ≈
**1,1 GiB/rank**. Hàng `@10240` vì thế là 14,1, **không** còn dưới trần; `tests/plan_peak.py [mirror]`
buộc `train.cu`, `memmodel.py` và ô này dùng chung phép tính đó.*

Giá của **từng đòn một**, cộng dồn trên nền S0-new (13B @ ctx 10240, world=2, mỗi hàng bật thêm đúng
một item trên hàng trước):

| đòn cộng dồn | weights | act | 13B @10240 | Δ |
|---|---|---|---|---|
| **P3 item 1** — int8 master (w 4→1 **trên ma trận ternary**) | 88,4 | 22,7 | 112,8 | **−36,1** |
| **P3 item 2** — grad stream (g 4→0) | 38,9 | 22,7 | 63,3 | **−49,5** |
| **P3 item 3** — Adafactor thay Muon (s→0,0016) | 13,4 | 22,7 | 37,9 | **−25,4** |
| **S1** — boundary xuống host (γ→0, resident 1) | 13,4 | 14,2 | 29,4 | −8,5 |
| **P2b** — checkpoint per-op (α 77,7→30) | 13,4 | 5,6 | **20,8** | −8,6 |
| **P4** — weight-shard ×2 | 6,7 | 5,6 | 14,1 | −6,7 |

*(Bảng trên là output của `memmodel.parts(48,4736,10240, world=2, ce_chunk=2048)` với từng sub-item bật
một mình, column `weights`/`act` tính bằng GiB/rank. Nó nói thẳng: **ba item của P3 tự nó là 111 GiB,
P2b là 8,6** — và P3 item 2 (grad stream) mới là item lớn nhất, không phải int8. **Hai hàng đầu từng
không phải một rung chạy được**: item 1 một mình để 12/16 ma trận *đứng yên hoàn toàn* vì update nằm
dưới quantum int8, và **2a (dither, cũng 06/11) đã trả đúng chỗ đó — `moved == 24/24`** — nên từ hôm
qua hàng "item 1" là trạng thái train được thật, với điều kiện chạy mặc định `int8_sr=1` (12.2 P3 item
2). **Cập nhật 07/11, kiểm lại từng con số của bảng này bằng code + `scripts/memmodel.py` + `plan=1`,
không đọc lại văn bản**: bảng tái lập **chính xác từng hàng** — S0 **148,9**, và `train.cu` nói
**148,90** cho cùng shape (`opt=muon world=2 ctx 10240`); `tests/plan_peak.py [mirror]` là cửa giữ hai
bên lệch nhau dưới **0,02 GiB** ở *từng* rung (S0 148,90 · S1 140,41 · S2 131,79 · S3 20,77 · S4 14,05 ·
S4b 12,24 · S4c 18,21). Δ = **−36,1 / −49,5 / −25,4 / −8,5 / −8,6 / −6,7**, `s→0,0016`
(đo 0,001555 B/param/rank), và Muon `s` = **4,11 B/param** ở `world=1`. *Một con số trong bản 12.0 đầu
đã bị bỏ: `151,0` từng xuất hiện ở hàng S0 không tái lập từ `plan=1` lẫn `memmodel.py` hôm nay (148,9),
và §11.5 hiện không còn ghi con số nào như vậy — nó là số của bản nháp, không phải số của bảng này.*
Đã ship thật tính đến hôm nay là **1 + 2a + 2b-i + 3**:
2b-i có gate xanh 07/11 (`tests/int8_master.py [stream]`), item 3 có gate xanh 07/11
(`tests/adafactor.py`, 16 check, xem 12.2 P3). Nợ còn lại của hàng "item 2": **2b-ii** (accum>1, world=2,
clip toàn cục — `train.cu` đang `exit(2)` ba cánh đó) và **`int8_master=1` + `world>1`** cũng bị `rc=2`
vì trao đổi weight của `ddp` chưa biết layout SowQW. Nghĩa là −36,1 và −49,5 vẫn là *giá của thiết kế*,
chưa phải *số đo trên card*: peak tụt thật chỉ khi 2b-ii về đích cùng item 1.)*

**P2b không phải một đòn tùy chọn.** Mọi hàng int8 ở trên đều *tự pins* `alpha=30`. Chạy lại chúng với
α = 77,7 thật thì **S4 = 22,7** ở ctx 10240, **16,7** ở ctx 6144, **13,7** ở ctx 4096; bỏ luôn P4 thì
S3+S1 đứng ở **29,4 / 23,4 / 20,4**. Tức là **không có P2b thì ctx 10240 không tồn tại ở bất kỳ hàng
nào**, kể cả hàng cuối, và khi đã có P2b thì ctx 10240 vẫn đứng ở **14,1 — trên trần** — nên ô thực
sự đáng nhắm là **S4b (12,2)**.
Chiều ngược lại thì không đổi: P3 không đụng một byte activation nào, nên giá của nó (−111) đứng nguyên
dù α là 77,7 hay 30. ⇒ thứ tự đúng là **P3 rồi P2b**, và P2b chuyển từ "đòn mua trần 1,34 B" thành
*điều kiện tiên quyết của mọi ô dưới 14 GiB* — xem thêm §12.5 (G2) và 12.6 mục 5b.

*(Hai hàng S0/S1 vừa tụt **18,3 GiB** — đúng `101,3·u` ở C4736/ctx10240, tức toàn bộ là α: P2a, chưa
phải P2. Hệ quả cho P2: hàng S2 vẫn 131,8 (nó tự pins `alpha=30`), nên từ S0-new P2 chỉ còn hứa
**17,1 GiB** — 8,6 cho α 77,7→30 và 8,5 cho γ→0 — thay vì **35,4** như bản trước. **S3 vẫn là bậc
quyết định** (131,8 → 20,8): sau P2a, phần lớn chênh lệch của thang nằm ở dtype, không ở activation.)*

*(S1 và các hàng dưới nó nhích +0,18 GiB so với bản nháp: P1 đo thật và hoá ra offload không lấy đi
`L·u` mà là **`(L−1)·u`** — replay luôn cần **một** boundary trên card, nên công thức có thêm số hạng
`resident=1`. `memmodel.py` và `train.cu` cùng mang số hạng đó, `tests/plan_peak.py` buộc hai bên
khớp rung theo rung.)*

Đọc bảng theo hàng, ba kết luận:

1. **S1+S2 một mình không cứu 13B** (131,8) — vì ở 13B thì `w+g+s = 10,06 B/param` mới là tường,
   không phải activation. Activation chỉ là tường ở model nhỏ ⇒ S2 mua cho bạn **trần 1,34 B**, rất
   đáng làm, nhưng không phải cho 13B.
2. **S3 là cánh cửa thật**: bỏ `4·P` weight (đúng 97,2 % của nó), `4·P` grad và `4·P·f` momentum, 13B
   rơi từ 131,8 xuống **20,8**. Một mình S3 vẫn chưa vừa (cần thêm S4).
3. **S4 giờ KHÔNG còn là ô "vừa với margin 0,5 GiB"** — nó là **14,1**, tức đã vượt trần 14 trước khi
   `cudaGraph` và fragmentation kịp góp, và nó CẬP CHỜ đủ năm đòn kia cùng một lúc. Ô đáng nhắm là
   **S4b** (α=20 ⇒ **12,2**, margin 1,8 GiB) hoặc **S4c** ở ctx 6144/4096 (**14,0 / 11,9**): muốn
   ctx 10240 thì phải xuống α thêm ~6u nữa so với mục tiêu P2b, hoặc chấp nhận ctx 6144.

**Đây là chỗ §11.5 sai và tôi sửa lại:** các hàng H/I của §11.5 **chưa từng tính tới** hai đòn
*không phải phép chia* — grad stream và boundary offload host — và vì thế mới kết luận "hết đường
trong nước / cần 4 card". Có đường trên 2 card — chỉ là nó đi qua một engine chưa tồn tại chứ không
qua một knob.

### 12.2 Năm gói việc, theo thứ tự bắt buộc, kèm chỗ sửa và gate

**P0 — Máy đo, và boundary gradient — ✅ XONG (04/11, không đổi một bit số học).**
(i) `plan=1` thành thuần host: `src/train.cu` bỏ `m.build()` khỏi đường plan; `print_plan()` in đúng
công thức 12.0 (α=179, γ=1, CE 3 buffer, `count_params()` đếm theo shape list của `build()`);
`peak=<GiB>` **từ chối** shape không vừa trước khi cấp phát; và `alpha/gamma/w_bytes/g_bytes/
weight_shards/adafactor` mô phỏng từng bậc của 12.1 ngay trên command line.
(ii) **Cơ chế thật khác chỗ bản này chỉ.** `out->grad` (`src/model.cu`, `backward_ckpt`) **không** phải
thứ tích luỹ — `arena_free_after()` giải phóng nó ngay trong iteration. Cái tích luỹ là
**`ck_b[i]->grad`**: boundary là leaf, mà `~Tensor` của leaf chỉ chạy ở `ckpt_release()` cuối step, nên
cả L tensor `[B,T,C]` gradient sống suốt step. Fix: **trao tay** thay vì copy
(`out->grad = ck_b[i]->grad; ck_b[i]->grad = nullptr;`) — `~Tensor` (`src/model.cu:448`) `delete grad`
nên phải null thật, và nó về lại arena cùng block._bonus: cái `cudaMemcpy` D2D mỗi block mỗi
micro-batch biến mất luôn._
**Số đo, không phải tuyên bố** (1× RTX 3060, C768/T10240/V221/adamw/world=1, `arena_peak` GiB):

| L | 2 | 4 | 8 | 16 | 24 | Δ/layer |
|---|---|---|---|---|---|---|
| trước | 5,71 | 6,05 | 6,73 | 8,10 | 9,47 | **5,83 u** |
| sau (P0-c) | 5,68 | 5,96 | 6,53 | 7,66 | 8,79 | **4,83 u** |
| sau (**P2a**, 06/11) | **2,68** | **2,99** | **3,56** | **4,69** | **5,82** | **4,90 u** |

Δ`live`/layer không đổi (3,83 u = 7.534.848 param × 16 B) ⇒ cắt đúng 1 u/layer, và ở 13B/ctx 10240 đó
là **`L·u` = 8,5 GiB/rank**. Hàng deploy §10.2 cũng tụt 9,28 → **8,96** = đúng `L·u` (0,32 GiB) — bằng
chứng thứ hai,độc lập. Số buffer/step giảm đúng L lần. Hàng P2a giữ nguyên *cơ chế* của P0-c (Δ/layer
vẫn ≈ 1 u boundary) nhưng lấy thêm 101 u ở mọi hàng — đó là grad buffer, xem **P2a** bên dưới.
Gate: `plan=1 n_layer=48 n_embd=4736` chạy trên máy 12 GB, in **148,9** (167,2 ở α=179) và từ chối ⇒ qua; Δ/layer = Δlive
+ 1,00 ⇒ **`tests/ckpt_peak.py`**; C++ ≡ python rung theo rung + params ≡ `[build]` ⇒
**`tests/plan_peak.py`**. *"loss bit-identical" không phải gate khả thi*: hai run của **CÙNG** binary,
**CÙNG** seed đã lệch 3,5e-02 trên loss sau 20 step (lúc đó ghi là "cuBLAS reduction order" — xem
`scripts/dpcheck.py`), còn diff trước/sau bản vá là 3,0e-02, tức **trong** floor đó. **P2a chỉ danh được
thủ phạm cụ thể hơn**: không phải cublas (math mode đã là `CUBLAS_PEDANTIC_MATH`, `src/core.cu:512`) mà
là `atomicAdd` trong các kernel cộng grad (`src/ops.cu:439,481,513,747`) — và nó giải thích vì
sao floor *nhảy theo mẫu*, tới 300× giữa hai lần chạy cùng test. Phép thử tương
thích thật là `tests/ckpt_equiv.py` (grad_ckpt=1 vs =0, loss + grad từng param) và nó **xanh**.

**P1 — `ck_b` offload xuống host pinned (−8,7 GiB, ~150 dòng, không đổi số học) — ✅ XONG (05/11,
MẶC ĐỊNH TẮT).** *Bản nháp:* `ckpt_boundary` cấp `[B,T,C]` fp32 trên card rồi giữ tới `ckpt_release`.
Đổi: copy xuống host → `dev_free` ngay; backward copy ngược lên **một block tại một thời điểm**.
Gate: `peak` giảm 8,7 → ~0,4 GiB **và** `ms/bước` tăng < 8 %; nếu > 8 % thì PCIe/`/dev/shm` của T4
không như đo ở 12.4 ⇒ chuyển sang S4c và hạ ctx xuống 6144.
**Ràng buộc mới mà gói này tạo ra: host RAM phải chứa `L·u` = 8,7 GiB fp32 (4,35 fp16) mỗi rank.**

**Kết quả, và chỗ bản nháp sai:**
`ckpt_offload=1` (`Config.ckpt_offload`, default 0): slab pinned `L·u` cấp một lần ở forward đầu
(`ck_host_ensure` — host từ chối ⇒ in đúng số GiB + đường lui S4c rồi `exit(1)`, **không** âm thầm rơi
về card, vì rơi về card là làm giả số `peak`), `ck_stash`/`ck_upload`/`ck_retire` (`src/model.cu`),
`host_alloc`/`host_free`/`dev_release` (`src/core.cu` — `dev_release` mang đúng hai bước bookkeeping
của `~Tensor`, thiếu một là `graph`/`peak` mà cả §12 đọc theo sẽ sai).
Planner nhận cùng khoá: `gamma→0` **và `resident=1`**, thêm dòng PINNED host RAM; `memmodel.py` có
số hạng `resident`, `tests/plan_peak.py` mirror 7 rung + anchor S1.

**Cơ chế thật, khác bản nháp ở trên, và nó là toàn bộ chỗ dễ sai:** boundary **không** xuống host lúc
được tạo. Block i+1 đọc boundary i ngay trong forward, nên stash tại chỗ tạo cho `block_forward`
kế tiếp chạm `d == nullptr` — illegal memory access, đúng như lần chạy đầu tiên đã trả giá. Lịch thật:
forward trì hoãn một iteration (boundary i xuống sau khi block i+1 đã đọc), boundary đỉnh xuống **sau**
`layernorm` và lên lại **trước** `backward(loss)` vì `bwd_ln` (`src/ops.cu:441`) đọc `x->d` —
nghĩa là tensor mà cú đi đầu tiên cần lại chính là boundary L-1. `ck_v0` thì ở lại card vĩnh viễn
(mọi replay đọc nó). Không có `cudaDeviceSynchronize` nào: mọi copy đều trên đúng một stream, nên
D2H không thể bị H2D đọc cùng slot vượt, và buffer trả về cache chỉ được dùng lại bởi work cấp sau.

**Số đo** (1× RTX 3060, C768/T10240/V221/B1/accum1/world1, `arena_peak` GiB):

| L | offload=0 | offload=1 | Δ |
|---|---|---|---|
| 2 | 5,68 | 5,65 | −0,03 |
| 16 | 7,66 | **7,22** | **−0,44 = 15u = (L−1)·u** ✅ |

Dốc `peak`/layer khi offload = **3,83 u** = đúng dốc `live` ⇒ không còn buffer nào tích luỹ theo layer
nữa; tắt offload thì vẫn 4,83 u (`tests/ckpt_peak.py` chạy lại, PASS). Planner nói **7,22** cho đúng
shape vừa đo — anchor S1 trong `plan_peak.py`, và nếu bỏ `resident=1` nó sẽ nói 7,19.

*Bảng trên là số trước P2a; đo lại sau P2a (cùng hai gate, cùng lệnh):* L=2 2,68→2,65, L=16
**4,69→4,25 = −0,44 GiB** vẫn đúng `(L−1)·u`, dốc offload 3,90 u so với dốc `live` 3,83 (residual
0,07 u, trần 0,3), anchor S1 của planner thành **4,26 vs đo 4,25**. Tức phát hiện "offload tiết
`(L−1)u` chứ không phải `Lu`" **không phụ thuộc α** — nó là về số boundary trên card, còn P2a là về
buffer trong một lần replay.

**Thời gian — gate < 8 % chỉ đúng ở shape dài, và đó là một phát hiện chứ không phải điều kiện phụ:**
L=16/C768: **2893,8 → 3210,5 ms/bước = +10,9 %** cho 1006 MB/step ⇒ **3,18 GB/s**, đúng trần PCIe đo
ở 12.4 chứ không phải một stall. Tỉ lệ chi phí/compute ~ **1/C** (bytes ∝ `L·C·T`, thời gian ∝
`L·C²·T`), nên ở C=4736 nó là **10,9 % × 768/4736 = 1,8 %** — khớp 1,7 % đã viết ở 12.4 ⇒ qua gate ở
13B, **không qua** ở model nhỏ. Hệ quả: `ckpt_offload` giữ default 0, bật theo shape chứ không bật
trắng án.

**Tương thích số học** — `tests/ckpt_offload.py`, bốn check (`slope` · `drop` · `parity` · `vector`):
per-param allclose theo đúng luật `ckpt_equiv.py` (ATOL 1e-6, RTOL 2e-3): **0/270 param trượt, 0 về 0**;
‖Δg‖/‖g‖ sáu mẫu mỗi phía: offload 1,8e-05 / 3,3e-05 / 3,2e-05, hai run **cùng** arm 1,0e-05 /
2,8e-05 / 2,5e-06 ⇒ một phân phối, worst 3,3e-05, **trần 1e-3**.

Sáu bài học gate, bốn đầu đều là lỗi của chính bản này trong vòng một giờ:
1. **Trần không được đi theo nhiễu.** Bản đầu bắt offload ≤ **một** mẫu floor cùng arm; nó FAIL trong
   `make test` (6,4e-04 vs 2,8e-04) nhưng PASS khi chạy lẻ (1,26e-04) — mẫu floor tự nhảy 8× giữa hai
   lần chạy thì cái trần đó không kiểm gì cả. Floor giờ **in ra để đọc**, còn trần dựng trên nhiều mẫu.
2. **Gate phải chứng minh là nó bắt được lỗi, và số liệu phải chứng minh là đường đi được chạy.**
   Guard `[cfg] ckpt_offload cần grad_ckpt` (thêm vì một lý do khác) đã làm rớt một lỗ hổng to hơn
   nhiều: ba arm parity **không có `grad_ckpt=1`**, nên cả ba đi nhánh *không* checkpoint — path
   offload **chưa từng chạy một lần nào**, và mọi số "parity" đã viết ở trên là nhiễu của hai run
   giống hệt nhau. Sau khi sửa arm: mutant `ck_stash(in, i)` (lệch một slot, đúng thứ gate sinh ra để
   bắt) chấm **‖Δg‖/‖g‖ = 2,0e-01** — gấp trần **200×**, 183/270 param trượt allclose, 2 param về 0 —
   trong khi path đúng chấm 3,3e-05. Năm bậc độ lớn giữa nhiễu và bug là thứ biến 1e-3 thành số đo.
3. **Cùng lỗi đó, ở phía gate thời gian.** `tests/phases.py` `[cost]` enforced 5 % từ **một** mẫu mỗi
   arm; hôm nay arm `phases=0` đo **51,0 / 51,6 / 55,8 ms/step trên cùng một binary** và bản thứ ba làm
   gate FAIL (−6,3 %). 55,8 là một process khác giành GPU chứ không phải probe nặng — nhưng ở trần 5 %
   thì hai thứ đó không phân biệt được. Sửa: **min của 3 mẫu** mỗi arm (nhiễu chỉ có một chiều là *tăng*
   thời gian) và **giữ nguyên trần**; nới `COST_MAX` thì gate mất luôn nội dung. Đo lại: **+0,2 %**.
   Vế sau của bài học, do chính bản này: chạy *hai* `make test` song song làm bản sau chết giữa
   `ckpt_peak` với `device free 0,002 / 11,631 GB`. Suite có gate ms/step trên máy GPU dùng chung phải
   chạy **một mình**, và `MAKETEST_EXIT` phải là lệnh cuối cùng của pipeline — không đứng sau `tail`.
4. **Và chiều ngược lại của cùng lỗi đó**, 06/11: `tests/dp_overlap.py` `[early]` assert "mọi window
   của mọi step rời sớm trên release point" từ **một** sample 12 bước. Trong `make test` nó rơi một
   step (11/12) ở đúng arm `deep-ring` `ring=12`, còn chạy lẻ thì **3/3 pass 12/12** và chạy ngay sau
   `phases.py` thì **2/2 pass 12/12** — nên đây không phải regression của DDP (không một dòng
   `src/ddp.cu` nào đổi) mà là một **estimator một mẫu cho một đại lượng đếm chịu contention**. Vật
   mirror của bài 3: thời gian thì contention chỉ *tăng* (nên lấy min), số window rời sớm thì chỉ
   *giảm* (nên lấy **max**), và nó chỉ repeat arm khi sample đầu chưa đạt (tối đa 3), in đủ từng sample.
   Bằng chứng nó là estimator chứ không phải lời biện hộ: mutant `ring=2` (arm nông hơn số window)
   chấm **0/12 ở cả ba sample → FAIL**, trong khi `[curve]` vẫn agree ở **0,7× floor** —bug cấu trúc
   lặp lại mọi sample, nhiễu thì không. Bài học tổng: một phép đếm *timing* cũng phải được lấy nhiều
   mẫu theo đúng chiều mà nhiễu có thể đi.
5. **Và cùng lỗi đó, ở phía *mẫu số* của một cái trần tương đối**, 06/11: `tests/muon_resume.py`
   `[stream]` fail trong `make test` (`worst_s = 3,02e-04` so với `4 × floor_r` mà `floor_r` chỉ vừa
   `7,46e-05` → 4,1×) rồi **pass ở lần chạy suite kế tiếp trên cùng binary**. Số đo năm lần của chính
   `floor_r` (một sample của hai resume giống hệt nhau): `7,5e-05 / 1,2e-04 / 1,7e-04 / 1,9e-04 /
   2,9e-04` — **trải 3,8×**, trong khi `worst_s` (unbroken vs split) chỉ `1,3e-04 … 3,0e-04`. Trần đặt ở `4×` nghĩa là đặt *bên trong* đuôi nhiễu mà nó phải ngồi trên.
   **Bản sửa đúng là sửa mẫu số, không phải sửa trần**: floor giờ là **max của ba cặp**
   resume-giống-hệt (`res/res2`, `res2/res3`, `res/res3` — thêm một run ~5 s, in đủ ba mẫu) và
   `[stream]` giữ nguyên `4×`; đo lại, tỷ số sạch chỉ còn `0,8× / 1,0×` trên floor_max, tức margin thật
   ~4× thay vì một đồng xu. Riêng `[effect]` bắt buộc xuống `2×`: tín hiệu ổn định ở `1,16e-03` mà
   `floor_max` chạy `2,3e-04…2,9e-04`, nên đòi `4×` là đòi `1,0e-03` — gần đúng cái nó đo.
6. **Và cùng lỗi "gate không đi qua chính chỗ nó đo", ở phía mutant**, 07/11: `gradcheck [gstream]`
   được viết ba cánh *API* — encode/decode row-range, slice-GEMM với `lda` — và được tuyên bố là cánh
   chứng minh số học lát. Mutant **M2 = bỏ đúng cái `lda` override đó trong `bwd_tern`** sống sót cả ba
   cánh, vì mỗi cánh tự gọi `linalg::gemm` với tham số ĐÚNG: gate kiểm hợp đồng API chứ không kiểm
   call-site, tức là kiểm chính mình chứ không kiểm engine. Phải thêm `[gstream-bwd]` (một lá, một
   cotangent seeded, backward không-stream rồi streamed, so từng phần tử) thì M2 mới chết — 6 140/6 144
   phần tử, worst `9,45e+04×` bound. Người anh em của nó: bar `gnorm` của `int8_master.py [stream]` bản
   đầu đặt `1 %` theo cảm giác, và mutant **M1 = bỏ fold `k_gsq`** chỉ lệch `8e-4` (ma trận ternary là
   một phần của norm, embedding chiếm phần còn lại) nên sống; bar `2e-4` — dựng từ khoảng cách
   M1-vs-sàn `2e-6`, tức 100× — mới bắt được. Bài học tổng: **mỗi claim "cánh này bắt được bug X" phải
   có một mutant chạy thật, và mutant đó phải sửa code ở đúng chỗ production dùng, không ở bản sao
   mà gate tự dựng.**
   Bằng chứng không phải nới suông: mutant "load path đọc `.mub` rồi bỏ" (bỏ `slot->buf->from_host()`,
   vẫn đếm `restored++`) chấm **`[bytes] 0/24` + `[effect] 0,5× floor` + `[stream] 8,0× floor`** → FAIL
   cả ba. Và một bài phụ, vì chính bản này vấp: thử đầu tiên đặt `[stream]` = `max(1e-2, 12×)` nghe rất
   hợp lý (đúng luật `dp_overlap [curve]`) — và **làm rơi mutant**, 8,0× lọt qua trần 1e-2. Trần tương
   đối của một gate phải kiểm bằng mutant của chính nó, không bằng phép loại suy với gate bên cạnh.

**Đường nào đã thực sự chạy:** gate `vector` lần cuối trên binary có guard, trong cả suite — offload
**9,33e-05**, hai run cùng arm **9,54e-05**, trần 1e-3. Con số đó không phải một hằng số: sáu mẫu ở
trên chấm 1,8…3,3e-05, lần này 9,3e-05, và **tỷ số với floor mới là thứ có nghĩa** (0,98×). Gate
`parity` cũng in floor bên cạnh số đo: `blocks.7.att.x_g` lệch **1,329e-02** tương đối nhưng **cùng
param đó, cùng arm** lệch **1,328e-02**, và giá trị tuyệt đối nhỏ nên `atol` phủ — một mình con số
1,3e-02 trông như bug, đặt cạnh floor thì nó là nhiễu. Ngoài ba check của `ckpt_offload.py`, một smoke `world=2 +
grad_ckpt=1 + ckpt_offload=1` (L4/D384/ctx512, 6 bước rồi **resume** sang bước 7-9, `save_every=3`) đi
xuyên fork + `/dev/shm` + ZeRO-1 shards + `overlap=1`: mỗi rank tự cấp slab riêng (`[ckpt]` in hai
lần), `ddp` không chạm buffer boundary nào, và loss nối đúng quỹ đạo cũ. Guard `[cfg]` đặt **trước
`fork`** nên tổ hợp sai chết trước khi rank 1 tồn tại — không có cảnh "rank 0 từ chối, rank 1 chờ
barrier".

Còn **G0 mở**: 8,67 GiB pinned/rank ở deploy, máy này 7 GB available nên chưa thử nguyên vẹn — cần
Kaggle kernel (chờ bạn cho phép đẩy). P1 vì thế đã xong **phía engine**, chưa xong phía *môi trường*.


**P2a — Nhả buffer mà backward đã dùng xong: α 179 → 77,7 (−18,3 GiB ở 13B, ~10 dòng, KHÔNG đổi số
học, KHÔNG đổi replay) — ✅ XONG (06/11).**
Bản P2 nháp đo α bằng `peak − graph` rồi *kể* nó là "live set của một block". Probe `SOW_OP_LIVE=1`
(mới, `src/model.cu`: in `arena_live`/`arena_peak` tại 9 mốc của `block_forward` và 4 mốc của
`backward_ckpt`, theo đơn vị u) cho thấy trần của một step ckpt **không nằm ở values**:

| mốc, L=2/C768/T10240, replay block 1 | live u |
|---|---|
| vào `backward_ckpt` (trước head walk) | 10,9 |
| hết `block_forward` (values đã dựng) | 78,7 *(+63 u)* |
| **sau `backward_seeded`** | **192,9** *(+114 u)* ← trần của step |
| sau `arena_free_after` | 18,1 |

Hai sửa đổi, cả hai trong `run_walk` (`src/core.cu:395`):
1. `delete n->out->grad` ngay sau khi node fire. `out->grad` chỉ có **một** reader là `fn` của chính
   node đó; mọi consumer của `out` fire *trước* (walk là reverse topological) nên tổng đã chốt.
2. `arena_free_temps(m0)` theo cửa sổ của từng node (`m0 = g_tensors.size()` trước `fn`). An toàn vì
   (a) không `bwd_*` nào đăng ký node — mọi `new_node` nằm trong hàm forward, đã grep toàn `ops.cu`;
   (b) temp của `fn` không sống qua `fn`; (c) tổng còn chờ là `ins[i]->grad`, cấp bằng `new Tensor`
   nên *không* nằm trong `g_tensors` — vì vậy cửa sổ này không cần keep-list.

*Số:* α **179 → 77,7**; peak `[bench]` L2/L8/L24 **5,68→2,68 / 6,53→3,56 / 8,79→5,82 GiB**, deploy
L12/V65536 **8,96→5,68**; 13B S0 **167,2 → 148,9 GiB**, trần ctx 10240 **0,67 → 0,87 B**. Mỗi hàng
tái lập tới chữ số in ra, 3/3 lần. Thời gian: không có bằng chứng hồi quy (L=16/T10240 2893,8 →
2836,3 ms/bước, và đi *ngược* hướng ta không mong, nên chỉ ghi là "không thấy tốn"); `phases`/
`dp_overlap` xanh.

*Không phủ định P0-c.* Item 2 ở trên từng ghi "không phải `out->grad` (buffer đó `arena_free_after()`
giải phóng ngay trong iteration)" — đúng cho *cái mà P0-c phải cắt* (buffer gradient của **boundary**,
thứ sống suốt step vì lá chỉ nhả ở `ckpt_release()`). `out->grad` mà P2a nhả là gradient của **tensor
trung gian trong một block**, thứ trước đây nằm chờ tới teardown của chính block đó. Hai phát hiện khác
nhau về hai buffer khác nhau, và P0-c vẫn là lý do Δ`peak`/layer = 1 u chứ không phải 2 u.

*Suite:* `make test` **exit 0**, 13/13 bước của target `test:` (gradcheck, ckpt_equiv, ckpt_peak,
ckpt_offload, plan_peak, muon_check, muon_resume, muon_dp, phases, lr_schedule, dp_overlap, dp_teardown,
vocab_map) — **14 từ 06/11** (`int8_master.py`, P3 item 1+2) **và 15 từ 07/11** (`adafactor.py`, P3 item 3);
danh sách trong ngoặc trên bản cũ **thiếu chính `int8_master.py`**, tức nó đã sai từ hôm 06/11 chứ không
phải hôm nay. Trong suite, gate parity của P1 đọc `‖Δg‖/‖g‖` cross **1,205e-05** với band same-arm
**1,269e-05** — hai arm không phân biệt được, đúng như thiết kế.

**Phát hiện kèm, rộng hơn P2: engine không bit-reproducible giữa hai run cùng lệnh.** Tích luỹ grad
đi qua `atomicAdd` (`src/ops.cu:439,481,513,747`), thứ tự cộng do GPU chọn. Đo tại shape
parity (8 block/D384/ctx512, 3 mẫu/arm): `‖Δg‖/‖g‖` **cùng arm 1,7e-06 … 5,7e-04**, và param lệch
relative to nhất (`r_k` 6,4e-03, `x_g` 1,4e-02) đều có `|g|` cỡ 1e-6…1e-5 tức **dưới median 10–20 lần**
với `same_rel` cùng cấp. Hệ quả cho *mọi* gate parity trong repo (kể cả diễn giải 118/500 của §11):
một khoảng trần dựng từ **một** mẫu floor là vô nghĩa. `tests/ckpt_offload.py` viết lại theo đó —
per-param judged bằng allclose **và** 3× jitter của chính param, vector ceiling
`max(2× band đo trong run này, 3e-3)`. Mutation test vẫn thắng áp đảo: off-by-one `ck_stash(in, i)`
chấm **5,85e-02 = 19× trần**, 1463/2430 cặp param fail, 18 param về 0, exit 1 — path đúng 6,05e-05.

**Còn lại của P2 (replay per-op) đã bị định giá lại, và rẻ hơn nhiều so với chính nó tưởng.** Sau P2a,
hàng S2 (α=30) chỉ còn cách S0-new **17,1 GiB** ở 13B (8,6 từ α 77,7→30 + 8,5 từ γ→0) thay vì 35,4 —
đổi lấy **+30–40 % GEMM**. Phần values thuần còn lại là 63 u, trần một op lẻ là ~15 u (cột `peak` của
probe). Kết luận tạm: **P2a ăn hết phần rẻ; per-op replay nên làm sau P3**, vì P3 mới là bậc thay đổi
131,8 → 20,8.

**P3 — Storage: int8 master + grad stream + Adafactor factored (−111 GiB, ĐỔI số học, nhiều tuần).**
Ba việc, theo đúng thứ tự này:
1. **`SowQW` int8 + dequant thẳng vào `Weff`** thay cho ternary-fp32. **Rẻ hơn PLAN cũ tưởng**:
   `ternary_linear` (`src/ops.cu:395-412`) **đã** materialise `Weff = mk(W->shape)` fp32 mỗi lần gọi và
   đã lưu nó trên node — nên chỉ đổi **nguồn** của `Weff` (input của `wternary` từ `float* W` thành
   `int8* codes + scale`), **GEMM không đổi một dòng nào**. `p->d` của leaf trở thành codes;
   `save_checkpoint`/`read_leaf` phải theo đó.
   - **✅ ĐÃ CODE XONG (06/11), đúng như mô tả đó: `ternary_linear` đổi 4 dòng, GEMM nguyên.**
     `Tensor::{q,qs,qbytes,qsbytes}` + `release_master()` (`core.h`), `k_tern8_encode`/`_decode`/
     `tern8_encode|quantize|decode|load_host|to_host` (`ops.cu:201-273`), `use_int8_masters()`
     (`model.cu:191`) chạy ngay sau `build()` và trước resume; Muon và AdamW cùng một khuôn
     *decode → `k_apply`/`k_adamw` trên scratch fp32 → re-encode* (`muon.cu:235-240`, `adamw.cu:126-133`);
     checkpoint **ver 3** = `[numel codes][rows fp32 scales]` per leaf, `ckpt_fp32=1` xuất ra ver 2
     fp32 cho `sowc2pt.py`/evaluator 2.1; planner có `weight_bytes()`/`budget(...,int8_master)` và
     `memmodel.tern8_bytes()` là bản sao Python, `tests/plan_peak.py [mirror]` buộc hai bên khớp.
   - **Số đã đo** — idempotence từng byte: `codes_diff=0 scale_drift=0` (`gradcheck [tern8]`);
     giá chất lượng: **0,68 %** mức ternary đổi, scale cả ma trận `1,00006×`; ở 13B item 1 lấy
     **36,09 GiB/rank** (148,9 → 112,8 — `int8_master=1 plan=1` và `memmodel` khớp tới 0,01),
     `peak` một run nhỏ xuống **0,46 vs 0,48 GiB**; `tests/int8_master.py` **40/40 check** pass (bản 06/11 có 28; `[stream]` của 2b-i thêm 8, các cánh refuse thêm phần còn lại) và
     mutation test (đổi quantiser về scale-theo-mean) làm **đúng 3 check [roundtrip]/[export] fail** —
     gate không phải trang trí.
   - **⚠️→✅ VÀ MỘT KẾT LUẬN PHẢI ĐẢO: item 1 MỘT MÌNH THÌ MODEL KHÔNG TRAIN — và nó đã được trả ngay
     sau đó bằng 2a bên dưới. Cái bẫy của item 2 đã được ĐO, không còn là lập luận.**
     `[shadow]` chạy hai arm Muon (cùng seed, 6 bước, `lr_init=6e-4` và
     `lr_init=0`) trên cùng 24 ma trận, cộng một cặp control `int8_master=0` để đo độ lớn update thật:
     *Tên knob ở đây là `lr_init`, không phải `lr`: `lr` không tồn tại trong `Cfg` và engine chỉ in
     `[cfg] unknown key 'lr' ignored` (`src/train.cu:280`) rồi chạy tiếp với **6e-4 mặc định** — tức một
     arm "lr=0" viết sai không hề tắt learning rate, nó chỉ là một arm bình thường đội tên arm tắt. Toàn
     bộ PLAN/README đã đổi sang `lr_init=`/`lr_final=` ngày 07/11 vì lý do đó.*
     **4/16 ma trận có grid thật di chuyển (update/quantum 1,89–2,28), 12/16 đứng yên hẳn
     (0,20–0,52)**, 8 ma trận zero-init thì luôn dịch vì grid của chúng là sàn 1e-30. quantum ở đây
     ~`1,3e-03` (= absmax/127) trong khi update tích luỹ 6 bước chỉ ~`3,3e-04`. Cơ chế: `k_apply` cộng
     vào **bản decode**, `tern8_encode` làm tròn kết quả, phần dư dưới 1 code **bị bỏ** — và bước sau
     lại decode đúng master cũ, nên nó **không train chậm đi, nó không train**. Gate `[muon]` đồng thời
     chứng minh đây không phải write-back hỏng: 8 ma trận zero-init đều dịch, và **0** ma trận có
     `delta >= quantum` mà đứng yên.
     ⇒ (i) bảng "giá từng đòn" ở 12.1 vẫn đúng **về byte**, nhưng hàng "chỉ item 1" không phải một rung
     chạy được; (ii) **P3 phải ship item 1 + item 2 cùng lúc**, và fp32 shadow accumulate không còn là
     tối ưu chất lượng mà là điều kiện sống; (iii) nghiệm thu của item 2 viết thẳng vào
     `tests/int8_master.py`: `moved == len(T1)` ở đúng shape/lr này — **đã đạt, xem 2a bên dưới**.
   - **Ba lỗi gate này bắt được, phân loại thẳng:** (a) **regression do chính lần refactor này** —
     `load_checkpoint` **bỏ qua toàn bộ optimizer section**: tên lá được chuyển vào `LeafFile` để
     đọc dtype, nhưng vòng restore vẫn so `p.name==nm` với một `nm` chưa từng được gán ⇒ mọi resume
     "thành công" với `restored=0`, `m=v=0`, chỉ kèm một cảnh báo stderr. Không có `[roundtrip]` đếm
     `[resume] optimizer state N/N` thì lỗi này sống sót qua toàn bộ test suite cũ (các gate resume chỉ
     so loss curve, và curve vẫn đẹp vì optimizer self-correct sau vài step). (b) **có từ trước,
     trong HEAD**: `opt=adamw` không set lại `use_muon=0`, nên một arm A/B ghép sau `opt=muon` chạy
     Muon trong khi người đọc nghĩ là AdamW. (c) **có từ trước**: `resume=<file>` mà file tồn tại
     nhưng không đọc được rơi xuống "fresh" — train lại từ random weights rồi `save_every` **ghi đè
     lên checkpoint thật**. Giờ nó `return 2`; file absent vẫn fresh, vì kernel Kaggle luôn truyền
     `resume=`. (c) là hệ quả trực tiếp của refusal ver-3-into-fp3: từ chối mà không chặn đường ghi đè
     thì lời từ chối vô nghĩa.
2. **Re-encode tích luỹ được (2a) rồi Grad stream (2b)** — bản nháp gộp hai việc làm một vì 2.0 buộc
   như thế: `bwd_tern` (`src/ops.cu:363`) gọi `accum_grad(W, dW)` với `dW = mk(W->shape)`, chính là chỗ
   `4·P` grad ra đời (`core.cu:293-301` cấp grad cho mọi leaf trên mọi card), và thay nó bằng cập nhật
   master theo lát `chunk_rows` **đi kèm** cách tích luỹ phần dư dưới 1 code — nếu không, update cỡ
   `6e-4` nằm dưới 1 ulp của code int8 chỉ tồn tại nhờ SR trung bình, kiểu `2.0/sow-math-c` làm
   (`2.0/sow-math-c/src/cuda/adafactor.cu:148-162` — `k_apply` của 2.0, xem §11.3). **Đo hôm 06/11 mới thấy nửa tích luỹ là nửa sống: đây không
   phải "bẫy chất lượng" mà là bẫy trainability.** 6 bước Muon `lr_init=6e-4` ở shape gate làm **12/16 ma
   trận có grid thật đứng yên hoàn toàn** vì update ~`3e-4` nhỏ hơn quantum ~`1,3e-03`; không có cơ chế
   tích luỹ thì phần dư đó bị bỏ *mọi* bước, nên tham số không hội tụ chậm hơn — mà không đi đâu cả.
   Nghiệm thu đã viết trước khi code: `tests/int8_master.py [shadow]` phải đạt `moved == hết`, và
   `[muon]` phải giữ nguyên 0 trường hợp `delta >= quantum` mà đứng yên (chứng minh write-back ổn).
   - **✅ 2a (dither) ĐÃ CODE XONG 06/11 và NGHIỆM THU ĐẠT: `moved == 24/24`.** Không cần fp32 shadow
     cho mục đích trainability — cái shadow cần là **byte** của master, và dither giải quyết nó ngay tại
     phép làm tròn. Cơ chế: `k_tern8_encode(..., sr)` cộng `d = splitmix64(index)` vào `w/scale` trước
     khi `nearbyintf`, với `d` **cố định theo vị trí** (không RNG, không phụ thuộc step/resume). Một
     update `δ` code bây giờ tăng code của đúng những phần tử có `d >= 0,5 - δ`, tức ~`δ` frac phần tử
     — **kỳ vọng đúng bằng `δ`**, phần dư không còn bị bỏ mà rải ra không gian. `int8_sr=1` là mặc định
     (`Config::int8_sr`), `tern8_quantize` + đường migrate checkpoint vẫn round-to-nearest để master
     int8 khớp với file fp32 nó sinh ra.
   - **Số đã đo** — `tests/gradcheck.cu [tern8-drift]` (16.384 phần tử, update 0,2 code, các phần tử
     |code|=127 được ghim để scale không đổi): **RN đưa được 0,0 % update vào codes (0 phần tử dịch),
     dither đưa 99,9 % (3.249/16.254 = đúng 20,0 % như lý thuyết, mean 0,1983 code vs 0,1984 mong
     đợi), scale không dịch một bit**. `tests/int8_master.py [shadow]`: cùng seed 6 bước, `int8_sr=0`
     **12/24** dịch, mặc định **24/24**; `[muon]` vẫn 0 dòng lệch grid, `[roundtrip]` vẫn **byte-identical
     ở `lr_init=0`** — tức projection sống được với dither. **40/40 check** (đo lại 07/11 trong `make test`; bản viết hôm 06/11 là 28).
   - **Margin là phần phải giữ**: `|d| <= 0,5·(1 - 2^-12)`, không phải `|d| < 0,5`. Lý do số: giá trị
     on-grid decode rồi re-encode cho `v = q + n` với `|n| <= 2·ulp(127) ≈ 1,5e-05`, nên nếu `d` tiến
     sát 0,5 thì `q + n + d` vượt ngưỡng và **code đổi dù không có update nào** — vỡ luôn tính
     projection mà item 1 dựng. Margin 1,2e-04 = 8 lần `|n|`, mất 0,02 % tầm hoạt động của dither.
   - **Mutation test (06/11, cả hai hướng của đúng hai quyết định thiết kế)**:
     (i) đặt `Config::int8_sr = false` — tức ship lại nguyên item 1 — làm **đúng 3 check `[shadow]`
     fail** (`moved == all`, "hai arm phải khác nhau" với 0 matrix chênh, và dòng log nêu chế độ);
     `[roundtrip]`/`[muon]` KHÔNG bắt được vì chúng chạy theo mặc định, nên `[shadow]` là gate duy nhất
     của half-fix.
     (ii) bỏ margin của dither (`|d| < 0,5` thay vì `<= 0,5·(1-2^-12)`) làm **đúng 1 check fail:
     `[roundtrip]` — codes không còn byte-identical sau một bước `lr_init=0`**, nghĩa là projection của item 1
     thật sự vỡ khi không có margin. Đáng chú ý là `gradcheck [tern8-drift]` **xanh** ở mutation này:
     trên 16.384 phần tử nhân tạo, `fl(fl(q·s)/s) == q` gần như luôn chính xác nên `|n|` không chạm
     margin; phải ở ma trận thật của cả model (`int8_master.py`, 138 lá) phần tử xui mới xuất hiện. Kết
     luận thẳng: **margin không được đo bằng gate nhỏ**, và `[roundtrip]` là chỗ nó sống.
   - **🟡 2b — Grad stream (−49,5 GiB/rank ở shape deploy; 2b-i code 06/11 + gate xanh 07/11, 2b-ii còn nợ)**.
     Từ 06/11 đây chỉ còn là bài toán byte: nửa
     tích luỹ đã có nên 2b không còn bị buộc đi kèm item 1 vì lý do trainability nữa. Nhưng **đọc lại
     code trước khi code (06/11) cho thấy nó không phải một việc mà bốn việc**, mỗi việc có một điều
     kiện đúng của nó:

     1. **Chỗ cấp phát không phải `bwd_tern`.** `4·P` được sinh ra ở lần **chạm vào grad đầu tiên**:
        `accum_grad` (`src/core.cu:343-346`) tạo `dst->grad` bằng `dev_alloc(buf_bytes(numel))` và nó sống
        suốt quá trình train. Site thứ hai, `Tensor::zero_grad()` (`src/core.cu:296-298`), ở `world=1`
        **không ai gọi** — chỉ `ddp.cu:658-659` gọi, để hòm thư của peer tồn tại trước khi window được
        trao (mục 3). `bwd_tern` (`src/ops.cu:363-380`) chỉ là chỗ nó được cộng vào (`accum_grad(W, dW)`
        với `dW = mk(W->shape)`). Nên "`bwd_tern` trả grad theo lát" tự nó **không làm `4·P` biến mất** —
        điểm cắt nằm ở `accum_grad`, và mọi đường đang đọc `W->grad` (`k_gsq` của norm, `k_mgsq` của clip,
        `AdamW::apply`, `Muon::zero_grad`, `ddp`) phải đổi theo. Per-row absmax vẫn là thứ *cho phép*
        requantize theo lát (**§D3**), điểm đó không đổi.
     2. **Điều kiện `accum`.** Vòng bước (`src/train.cu:1367 for(a…)`) **xen kẽ forward và backward theo
        micro-batch** (fwd :1194, bwd :1213), nên một update ghi vào master ngay trong backward của
        micro-batch `a` sẽ được forward của micro-batch `a+1` nhìn thấy: tức là **`accum` bước inner-loop
        chứ không phải một bước tích luỹ**, và global batch bị chia nhỏ `accum` lần — mọi parity đã ghi
        cho `accum=3` (§10, README) đổi theo. Comment ở `src/train.cu:1391-1394` nói thẳng điều kiện đó:
        phép trao đổi chỉ được fire ở micro-batch **đóng** tổng, "a leaf grad is added to once per
        micro-batch". Ở `accum=1` phép stream lại **đúng về thứ tự cập nhật** — đó là một nửa của
        "đúng tuyệt đối"; nửa còn lại là `grad_clip` và nó sai, xem mục 4. Nửa thứ nhất đúng vì backward
        không bao giờ đọc master (nó đọc `Weff`/`xq` đã lưu trong forward), nên ghi master giữa chừng hay
        cuối bước cho cùng một quỹ đạo.
     3. **Điều kiện `world=2`.** Ở DP, grad buffer **không chỉ là chỗ backward trả lời mà còn là hòm thư
        của peer**: chiều gửi đọc thẳng `t->grad->d + pc.lo` (`src/ddp.cu:603`), chiều nhận `k_gadd_avg`
        **cộng phần của peer vào chính ô đó**, và đoạn comment `src/ddp.cu:651-659` buộc mọi grad phải tồn
        tại **trước khi** một window được trao cho copy stream — vì phép cộng đó CÓ đọc đích. Nên 2b ở
        `world=2` kèm theo một việc mà PLAN chưa từng ghi: **chuyển toàn bộ ZeRO exchange sang đơn vị lát**
        (ô nhận là lát đang xử lý, không phải cả tensor).
     4. **Điều kiện `grad_clip` (đọc ra khi thiết kế 2b-i, cùng ngày 06/11).** `gscale` không phải một hằng
        số của bước: nó được tính **sau toàn bộ backward** từ `opt.gsq() + mu.gsq()` và, ở `world=2`, từ
        `ddp::share_norm()` (`src/train.cu:1460`), rồi mới đi vào `apply()` (`adamw.cu:31`
        `gi = g[i]*gscale`, `muon.cu:216` `k_mom(..., gscale)`). Phép stream thì **áp trước khi con số đó
        tồn tại**: không còn grad đã lưu để lấy norm, mà norm của cả bước thì chưa thể biết ở lát đầu
        tiên. Đây là xung đột *cấu trúc*, không phải sai số, và hai đường trả lời đều đổi thuật toán hoặc
        đổi bộ nhớ: (a) `gscale` trễ một bước — lệch đúng vào những bước clip bind, mà warmup bind rất
        mạnh (gnorm **378** ở bước 1 so với ngưỡng 1,0); (b) giữ nguyên `4·P` cho những bước clip bind —
        tức peak vẫn là `4·P`, nên không mua được byte nào ở worst case.

     Bốn điều kiện đó cắt 2b thành hai nấc ship riêng được, và để lại một quyết định thứ tự:
     - **✅ 2b-i (`accum=1` + `world=1` + `grad_clip=0` + optimizer elementwise) ĐÃ CODE 06/11,
       gate xanh 07/11.** Cơ chế: `Config::grad_stream` + `gs_rows` (mặc định 512 hàng), `Tensor::streamed` do
       `ternary_linear` mark và `accum_grad` đọc như "đừng cấp buffer" (core.cu — và *abort* nếu có ai
       đó vẫn định cộng vào lá streamed, vì một lá hai consumer sẽ áp update hai lần), `bwd_tern` chạy
       GEMM theo lát qua `linalg::gemm` với **lda override** (lát cột của `g` giữ pitch của ma trận mẹ
       — dẫn xuất cũ `tA ? M : K` sẽ đọc sai stride), và `AdamW::stream_apply` decode/apply/re-encode
       đúng `[row0,row0+nrows)` bằng `tern8_*_rows` mới. Refusal: `int8_master=0`, `opt=muon`, `accum>1`,
       `grad_clip>0` (mặc định 1,0 — nên knob này bị chặn ở cấu hình mặc định, đúng như mục 4 dự);
       `world>1` **không thành một nhánh** vì nó đã bị chặn hai dòng phía trên (`int8_master` + adamw +
       world) và bởi nhánh muon — thêm một refusal không bao giờ chạy là code chết.
       *Đo ở shape gate (`n_layer=4 n_embd=384`, Cout=384, 24 ma trận int8):* vram **0,61 → 0,57 GB**,
       graph peak **0,46 → 0,43**, và cái giá của GEMM nhỏ: **27,3 → 24,2 kt/s (−11 %)** ở `gs_rows=64`;
       ở `gs_rows=512 > Cout` chỉ còn MỘT lát nên giá gần 0 — tức chi phí là hàm của số lát, và con số
       thật phải đo ở Cout=4736 (10 lát), không phải ở đây.
       *Không hồi quy:* `make test` xanh trọn (exit 0, 0 FAIL) với code này trong tree, và `[roundtrip]`
       vẫn byte-identical — chính hai fact đó là bằng chứng `k_tern8_encode/decode` thêm `row0` và
       `linalg::gemm` thêm lda/ldb defaults đã không đụng đường không-stream, vì cánh đó so **payload
       codes** chứ không so loss.
     - **Bài học gate của 2b-i (06/11): loss parity KHÔNG chấm được việc này.** Hai lần chạy *cùng
       binary, cùng flags, cùng seed* lệch nhau **1,31e-02** (worst rel trên step 40..60 của một run
       60 bước ở `lr_init=6e-4`) vì backward của engine này đầy `atomicAdd`: layernorm `dw/db`
       (`src/ops.cu:439,481`), và wkv7 trong cùng file (`:686,719,747`) và `k_emb_b` (`:747`) — thứ tự cộng không tất định giữa
       các process, và sau 60 bước một lệch cuối-dpi đã khuếch thành phần trăm.
       Stream-vs-base đo được **1,1e-02 … 1,7e-02**, tức **ngay trong** cái sàn đó, còn `gs_rows=64` vs
       `96` vs `192` (ba đường stream chỉ khác nhau thứ tự quy giảm, hoàn toàn hợp lệ) lệch
       **1,38e-02 / 1,44e-02** — đúng bài học `parity_x` đã ghi: mọi ngưỡng mà một cặp same-path có thể
       straddle chỉ là trò tung đồng xu.
     - **✅ Gate 2b-i XANH 07/11 — và nó phải là exact/cấu trúc, đúng như bài học ở trên dự.** Bốn cánh,
       mỗi cánh một kiểu sai khác, đo trên `n_layer=4 n_embd=384` (`accum=1`, `grad_clip=0`, `seed=11`,
       6 bước):
       (i) **bốn refusal `rc=2`** trong `tests/int8_master.py [stream]`, kiểm cả *dây truyền miệng* của
           từng cái (`needs int8_master=1`, `Newton-Schulz`, `2b-ii`, `gscale`) — một knob âm thầm đổi
           nghĩa của "một bước" vẫn in ra loss curve hoàn hảo;
       (ii) **`buf` giảm đúng `6L` mỗi step** (`839 → 815` ở L=4), đọc thẳng từ dòng `[step]`, và **không
           đổi theo `gs_rows`**: `gs_rows=512 > Cout` là MỘT lát mà vẫn cắt trọn 24 buffer — tức cửa hàng
           bộ không phụ thuộc kích thước lát, chỉ tốc độ phụ thuộc;
       (iii) **một bước `lr_init=0` xuyên qua lát trả về checkpoint byte-identical** (cả `gs_rows=512` và `64`):
           `encode` là phép chiếu nên cánh này *miễn nhiễm butterfly* — đó là cánh exact duy nhất chạy
           trên model thật, và nó thay đúng chỗ mà loss parity không đứng được;
       (iv) **gnorm tại sàn**: `454,100 → 454,100` (`4e-6` rel, sàn run-to-run `2e-6`), bar `2e-4`.
           Con số `1 %` bản thiết kế đoán là quá rộng: mutant bỏ hẳn fold `k_gsq` (`M1`, đo 07/11) chỉ
           lệch `8e-4` vì ma trận ternary chỉ là MỘT PHẦN của norm (embedding vocab 8192 chiếm phần còn
           lại) — bar phải tính từ mutant, không từ cảm giác.
       Tỷ lệ code dịch thì **in ra để đọc, không xét**: floor same-flag đo được `2,7e-02…4,4e-02`,
       stream-vs-base `3,0e-02…4,8e-02` — cùng một tầm, đúng cái cách loss-parity đã chết, chỉ khác là
       lần này số liệu xác nhận điều ngược lại (lát KHÔNG thêm nhiễu), còn phán quyết để ở gradcheck.
       **Bài học thứ hai, mắc phải khi đo mutant:** `tests/gradcheck.cu [gstream]` ban đầu chỉ có ba cánh
       API (encode/decode row-range byte-exact cả hai chế độ dither, slice-GEMM với `lda` override bằng
       các dòng của full GEMM, single-slice **bit-identical**) — và mutant **bỏ `lda` ngay trong
       `bwd_tern`** (`M2`) sống sót cả ba, vì các cánh đó tự gọi `linalg::gemm` chuẩn chứ không đi qua
       call-site. Phải thêm `[gstream-bwd]`: cùng một lá, cùng một cotangent seeded, chạy backward
       không-stream rồi chạy streamed, so từng phần tử (`1e-4 + 1e-3·|ref|`). M2 chết ở đó với
       6 140/6 144 phần tử, worst `9,45e+04×` bound; M3 (dither thành index CỤC BỘ) chết ở
       `[gstream-rows] sr=1` với 798 code. Gate code một API mà không gọi API đó qua chính chỗ dùng nó
       thì không phải gate — nó là chữ ký có kiểm định.
     - **2b-ii (`accum>1` hoặc `world=2` hoặc `grad_clip>0`)**: mới là nơi số −`4·P` thật sự sống ở shape
       deploy (§10.2 đo ctx 10240 với `mb=1 accum=3`). Hai đường cho nó: **P2b** (replay per-op để tính
       trọn một lát cho cả tổng `accum` micro-batch trong một lần quét, không để lại store nào), hoặc
       **một bản sao codes đóng băng** cho forward đọc (+1·P ≈ 13 GiB, đổi `4·P` grad lấy `2·P` tổng ⇒
       **−36 GiB chứ không phải −49,5**, kèm chi phí copy toàn bộ weights mỗi bước). Đó là quyết định đổi
       thứ tự P3→P2b, ghi ở **12.6 5f**.

3. **Adafactor factored thay Muon ở 13B** — ✅ **đã code + gate xanh 07/11** (block dưới).
   Momentum của Muon là `4 B/param` trên các ma trận nó nhận = **24,1 GiB/rank kể cả đã shard theo ma
   trận**, và **toàn bộ state của recipe Muon = 25,5 GiB/rank** (`plan=1` in `2.06 B/param` ở shape deploy;
   phần còn lại là AdamW 8 B/param trên 2,8 % tham số ngoài `muon_takes`) — **không có chỗ ở bất kỳ hàng
   nào của 12.1**. Muon vẫn sống ở ≤ 4B. `muon_takes` bao **97,2 %** tham số ở 13B/V221 — số `plan=1` tự
   in: `matrices Muon takes: 12919504896 (97.2%)`; ba ô **96,9 %** còn nằm ở **§D1 · §11.4 · §11.7** là
   *cùng một đại lượng* — tỷ lệ `muon_takes` ở 13B/V221 — tính từ trước khi `count_params()` đếm thẳng shape
   list của `build()`, và ô `24,0` của §11.4 không đổi vì `4×0,972×P÷2` = **24,07 GiB**. Điều log 2×T4
   thêm vào là vế kia của câu: **cùng công thức** đó ở V=65536 ra **44,4 %**, nên `24,0` chỉ có nghĩa ở
   13B/V221 — `runs/kaggle-muon-dp-t4.log` có cả hai dòng engine in —
   đổi optimizer là đổi **toàn bộ** quỹ đạo.
   *Sửa số 07/11: dòng này từng viết **24,7 GiB/rank**, tức `4·P/2` — 4 B/param nhân trên **toàn bộ** tham
   số chứ không trên tập `muon_takes`; engine không có cách tính đó nên con số không tái lập từ công thức
   nào (lệch 0,6 GiB, và theo hướng che nhiều hơn thực tế).*

   **✅ ĐÃ CODE + gate (07/11) — engine, state, và ba chỗ định giá phải khớp nhau:**
   - `src/adafactor.h` / `src/adafactor.cu` (`Adafactor::init/step/apply/save/load/setup`, `Item::factored`);
     `opt=adafactor` **chọn optimizer**, còn `adafactor=1` chỉ **định giá** cho `plan=1` hai rung mà engine
     chưa chạy thật (int8 master + grad stream).
   - **State = `(rows+cols)·4` khi cả hai chiều ≥ `ADAF_MIN_FACTOR_DIM=128`**, ngược lại giữ `rows·cols·4` —
     cùng quy tắc T5 (`min_dim_size_to_factor=128`), và **ngầm định "factor hết" là sai**: không ngưỡng thì
     state phình **4,7×** vì `r_k` (hàng `H·N=4736` nhưng cột chỉ 64) và **mọi vector `[C]` bị factor thành
     8·C cho C tham số**. Ngưỡng là **hằng số biên dịch, không phải knob runtime**: một knob `adaf_factor_dim`
     sẽ **đổi cả layout file `.afd`** chứ không chỉ hành vi, và `min_row_col` chỉ còn là tham số cho bộ định
     giá. Số đo ở shape dev (L2/C256/V1024) — `tests/adafactor.py [rule]`: **72/72 mục khớp
     `ADAF_MIN_FACTOR_DIM=128` trên cả hai chiều**, **14 mục mà `(rows+cols)` thật sự rẻ hơn**, và shape này
     trả **876.544 B thay vì 9.218.048 B** nếu không factor (**−8.341.504 B**) — đúng cái-term mà cột `s` của
     12.1 được dựng từ.
   - **Giá của `s` phải là MỘT con số ở ba chỗ**: `train.cu::adafactor_state_bytes()`,
     `memmodel.adafactor_bytes()`, và số byte gate đọc từ file `.afd` thật. Ba chỗ đã **lệch nhau ngay lần
     port đầu** (thiếu `w+b` của `ln0` — block 0 giữ một cặp ln nữa mà `L·per_block` không đếm), nên
     `tests/adafactor.py` so ba chỗ bằng số với cửa 0,5 % và `--plan` in `s` cho cùng shape:
     **876.544 B = 0,3804 B/param**, `plan=1 opt=adafactor` in **đúng 0,38**. Ở 13B chính engine nói
     Muon **148,90** → adafactor **123,47 GiB/rank**, Δ **−25,43** — tái lập hàng "item 3" của 12.1.
   - File per-rank `.afd` (`SADF` v1) lưu **cả `t` và `step`**, và resume **từ chối khi một trong hai khác**
     — không âm thầm dùng buffer của step 4 cho step 1999 (bug thật ở đường Muon: `3086571` lưu `step`
     nhưng bỏ qua nó khi nạp).
   - **`tests/adafactor.py`: 16 checks / 0 fail** — năm nhãn `[file] [rule] [refuse] [resume] [smoke]`:
     `[file]` `.afd` **880.739 B file / 876.544 B payload** = engine = `memmodel` = `--plan in `s``;
     `[resume]` **72/72** + `adaf_step` nối đúng, split-vs-một-mạch **2,20e-07 = 0,6× sàn**, thiếu `.afd` ⇒
     **1,40e-01 = 400.939× sàn** (chính cánh này là lời buộc "file được **đọc**, không chỉ được viết"; **sàn
     được đo lại mỗi run** nên tỷ số dao động — lần chạy lẻ 07/11 in ra 1,2× và 716.643× trên cùng số tuyệt đối,
     và đó là lý do cửa là tỷ số chứ không phải epsilon); `[refuse]` **ba** cánh; `[smoke]` `7,0378 → 0,4608`
     sau 60 bước int8+dither+factored, 10-step mean **6,5348 → 0,5530**. `make test` **rc=0** với gate này đã
     nối vào target `test:` (đo 07/11, chạy trong suite thật).
   - `tests/gradcheck.cu [adaf]`: 8 nhánh, **cả ba mutant bị bắt** (`eps1 1e-30→1e-6`: `[rule] 3447×`,
     `[noclip] 2590×`; `atomicAdd→store`: `[order] 38×`, `[rule] 3,5×`, `[noclip] 3,9×`) — tức cửa `1×`/`1,15×`
     đo đúng cái mà **toàn bộ khoản tiết kiệm của item 3** đặt lên: `nu_c` là **tổng** theo cột, `nu_r` là
     **trung bình** theo hàng, clip RMS tính từ `g` nguyên bản **trước** `gscale` (`adafactor.h` chép lại hai
     chỗ 2.0 từng làm sai, và cả hai bản sai đó đều *train được* — gate không được phép chỉ cần loss giảm).
   - **Hai refusal `rc=2`** đã code, đã gate (`[refuse]`): `grad_stream=1 + opt=adafactor` (vì `nu_c` là tổng
     theo **hàng** của nguyên ma trận nên lát 512 hàng không đóng nổi cột nào; đường đúng của cặp này là
     **2b-ii**, khi một lát tích luỹ trọn `accum` và clip thành toàn cục), và ~~`int8_master=1 + world>1`~~
     — **đã gỡ 07/11**: weight exchange của DP giờ chở `SowQW` (1 B code/param + 4 B scale/hàng) thay vì
     `t->d` fp32, gated bằng một phát biểu **bit-for-bit không tolerance** (12.6 **5g**; nhánh
     `dp_int8_w2` chạy thật trên 2× T4, plan **2,13 GiB/rank**). Refusal thế chỗ là
     `grad_stream=1 + world>1`, tức cái giá còn lại của 2b-ii.
   - **Chưa có**: **G3** — A/B 500 câu **ở 191 M** (`muon+fp32` reference **118/500**, `adamw+int8+SR`,
     `adafactor+int8+SR`; `tools/ab_opt.py` nhận tên nhánh bằng đúng tên thư mục nên nhánh mới **không cần
     sửa harness**, chỉ cần run). Kể từ 07/11 G3 chạy được ở **đúng shape của reference** (`world=2`,
     12.288 token/bước) chứ không phải bản world=1 co lại — #25 chính là thứ mở cửa đó; và vì
     `grad_stream` vẫn bị chặn ở `world=2`, hai nhánh int8 là `int8_master=1 int8_sr=1 grad_stream=0`.
     Chi phí ~10,3 h/epoch/nhánh ⇒ hai phiên, chưa nộp (12.6 5g có lệnh). Và `.afd` trên host 2× T4 chưa đo.

*Hai điều bản nháp chưa ghi (đọc engine + `2.0/` ngày 06/11); điều thứ nhất đã bị chính code của nó bác:*

- **Gate "bit-identical" là SAI, và layout đã dựng là per-row absmax — không phải mean per-matrix.**
  Bản nháp đoán rằng lưu `(q, scale)` bằng đúng phép quy giảm `scale = mean|w|` của `wternary`
  (`src/ops.cu:173-198`) sẽ cho `dequant(q,scale)` **chính là** mảng `Weff` engine viết ra, từng bit.
  Sai ở chỗ **mean-based scale không có bất động điểm**: `mean|q·s| = s·mean|q|`, nên mỗi lần optimizer
  viết lại master thì trọng số co thêm một hệ số `mean|q|` (~0,5) — một bước `lr_init=0` cũng làm weights
  *dịch chuyển*, và đó không còn là "đổi cách lưu" mà là "train lại". Layout đã code vì thế là
  **`SowQW` per-row, `scale = absmax(row)/127`** (`k_tern8_encode`, `src/ops.cu:246-262`) và phép ternary
  vẫn chạy lúc forward, **tại chỗ** trên `Weff` vừa decode (`wternary(Weff,Weff,n)` — `k_wtern_apply` đọc
  và ghi cùng chỉ số trong cùng thread nên in-place hợp lệ; GEMM không đổi một dòng nào như mục 1 hứa).
  Hệ quả: forward **không** bằng fp32 từng bit. Hai gate thay thế, và cả hai đã đo:
  **idempotence chính xác từng byte** — `encode(decode(q,s)) == (q,s)`: `codes_diff=0, scale_drift=0` —
  và **giá thực**: `0,68 %` mức ternary đổi so với master fp32, scale cả ma trận lệch `1,00006×`
  (`tests/gradcheck.cu [tern8]`; dựng lại đúng phép tính đó bằng numpy trên một draw khác cho `0,39 %` —
  hai số là một hiện tượng, không phải hai kết quả mâu thuẫn). Rủi ro số học vẫn bắt đầu ở chỗ optimizer
  viết lại master ⇒ thuộc **G3**, không thuộc item 1.
- **Đã có sẵn một bản chạy được để port, không phải viết từ đầu.** `2.0/sow-math-c` đã có int8 master
  (`SowQW`: `int8 q` + `float scale`), ternary-from-int8 (`sow_ternary_quant`), và Adafactor factored
  ghi thẳng lại master theo lát `chunk_rows` với SR (`sow_adaf_step` / `k_apply`, 269 dòng). Item 2 và 3
  vì thế là **port + kiểm chứng**, không phải thiết kế — nhưng `k_apply` của 2.0 đúng là cái bẫy mà bản
  này cảnh báo: nó tính `w` trong register rồi requantize ngay, **không có fp32 shadow**, nên sub-ulp
  chỉ sống nhờ SR. "nhiều tuần" của bản nháp là ước lượng cho một engine chưa tồn tại; nó dài hơn ước
  lượng port, ngắn hơn "từ đầu".

Gate (cũng là **G3** ở 12.5): A/B 500 câu trên 191 M, ba nhánh cùng session/cùng seed —
`muon+fp32` (reference **118/500**), `adamw+int8+SR+shadow`, `adafactor+int8+SR+shadow`.

**P4 — Weight-shard ×2, FSDP-like (−6,4 GiB, sau P3).**
Hạ tầng đã có một nửa: `ddp::owned_range` **đã** cắt theo cả ma trận (`src/ddp.cu:894`) và
`muon.cu:118-124` đã từ chối nếu một cắt nằm giữa ma trận. Cái mới: all-gather theo block trước
`block_forward`, release sau.
**Phản đối "sẽ chết vì băng thông" đã kiểm và nó SAI ở ctx dài**: gather 6,19 GiB/rank/step × 6 pass
(fwd+bwd cho 3 micro-batch) ≈ 37 GiB, ở 2,85 GB/s = **13 s**, trong khi một step 13B/ctx10240 dài
**~1097 s** (§11.6: 56 tok/s) ⇒ **1,2 % overhead**. FSDP trên T4 sống được **chính vì** ctx dài: tỉ lệ
đó xấu đi ∝ 1/(B·T) — ở ctx 512 nó là ~25 % và chết. Điều kiện: gather một lần cho cả step,
không gather lại mỗi micro-batch.

### 12.3 Và vẫn còn một tường nữa: thời gian. "13B" phải đổi định nghĩa

Bộ nhớ sau S4 là **14,1 GiB/rank** (α=30, 12.1) — chạm trần chứ chưa có margin; ô có margin là **S4b
(12,2)**. Nhưng một step ở `world=2, B=1, T=10240, accum=3` ăn
`10240·3·2 = 61.440` token và dài `61440 / 56 tok/s` = **1097 s ≈ 18 phút**, và từ đó:

| mục tiêu | token (cả hai rank — đây là token của corpus, không phải/rank) | fp32 | fp16@245 tok/s | phiên 11,5 h (fp32 · fp16) |
|---|---|---|---|---|
| 500 step | **30,7 M** = 21 % epoch | 6,4 ngày | **1,5 ngày** | 13,3 · **3,0** |
| 1.000 step | **61,4 M** = 42 % epoch | 12,7 ngày | **2,9 ngày** | 26,5 · **6,1** |
| 2.359 step = MỘT epoch trọn | 144,95 M | **30,0 ngày** | 6,9 ngày (§11.6 khớp từng chữ) | 62,5 · 14,3 |

⇒ Plan này chỉ có thể giao **"một 13B chạy được và học được"** — tức 1.000 step = 61,4 M token =
2,9 ngày fp16 ≈ **6 phiên nối tiếp**, resume qua `.dsam` (C3 đã xong). Không giao được "13B một epoch
trọn trên Kaggle". Muốn có epoch thì phần cứng phải đổi (§D4 `world=4/8` với NCCL — 4× A100 ~2 h,
8× L4 ~8 h, §D0), vì đó là FLOP chứ không phải byte: **không lever nào trong 12.2 chạm vào cột thời
gian**, trừ B1 (fp16 GEMM).

*(Bản nháp đầu của bảng này nhân token theo `B·T·accum` mà quên `world`, nên chép "30,7 M token =
1/5 epoch" cho 1.000 step — sai 2× ở đúng cột token, còn cột thời gian thì đã nhân đủ `world`.)*

### 12.4 Số đo mới, cho đúng các giả định của §12 (04/11, 1× RTX 3060 12 GB)

`/tmp/pcie/bw.cu`, pinned, 4 cỡ buffer 16→1324 MB: **H2D 2,83…2,85 GB/s · pageable 2,76…2,81 ·
pinned D2H 3,06…3,07**, **phẳng theo cỡ** (không có "đủ lớn mới đạt đỉnh"). Hai hệ quả:
* Pinned **không** nhanh hơn pageable trên máy này ⇒ giả định "pinned mua băng thông" ở `stage_upload`
  là sai cho H2D; và con số `/dev/shm` 2,9 GB/s của §1 **trùng khít** ⇒ hoặc cùng một trần, hoặc phép
  đo trước đó thực chất đo chi phí copy. Phải đo lại trên T4.
* Chi phí thật của P1: mỗi micro-batch đẩy `L·u` = **8,7 GiB fp32** xuống host rồi kéo ngược lên ⇒
  một step (`accum=3`) chuyển **52,2 GiB/rank**. Ở 2,85 GB/s = **18,3 s** trên một step 1097 s ⇒
  **+1,7 %**; boundary fp16-on-host thì còn **9,2 s = +0,8 %**. P1 rẻ, và đó là lý do nó đứng trước P2
  dù P2 mua nhiều GiB hơn — với điều kiện T4 thật cũng ~3 GB/s (đo lại, xem gạch đầu dòng trên).
  *P1 đã thi công và con số ngoài đời khớp phép tính này:* L=16/C768/ctx10240 chuyển 1006 MB/step và
  trả **+316,7 ms** ⇒ **3,18 GB/s** — nằm đúng dải 2,83…3,07 đã đo, và D2H là chiều nhanh hơn. Toàn bộ
  copy nằm trên stream compute nên **khôngOverlap một chút nào** (316,7 ms là nguyên vẹn thời gian DMA),
  tức 1,7 % kia là con số **bi quan**; dời stash sang stream phụ với event sẽ ăn bớt nó. Tỉ lệ
  chi phí/compute ~ **1/C** (bytes ∝ `L·C·T`, thời gian ∝ `L·C²·T`) ⇒ đo ở C768 ra +10,9 %, ngoại suy
  ra +1,8 % ở C4736. Chính vì thế `ckpt_offload` **default tắt** và bật theo shape.
Host RAM: **15 GB tổng / 7 GB available** (`free -g`) ⇒ **P1 không chạy được nguyên vẹn trên máy này**
(8,7 GiB fp32/rank, 17,4 cho hai rank). Hoặc boundary fp16-on-host (4,35 + 4,35 = 8,7 — vẫn vượt),
hoặc S4c (boundary fp16 trên card, ctx 6144), hoặc host phải ≥ 32 GB. **Đây là điều kiện tiên quyết
chưa biết của cả §12 và nó đo được trong 5 phút trên một Kaggle kernel.**

**P0 đã thi công xong (04/11)** — ba giả định của 12.0 từ đây là **số đo**, không phải hệ số phỏng
đoán. Kịch bản: `n_layer∈{2,4,8,16,24}`, `C=768, V=221, ctx=10240, micro=1, accum=1, world=1,
grad_ckpt=1`, đọc cột `(peak …)` của `[bench]` = `arena_peak` **GiB**.

| `ce_chunk` (V=65536, L=2) | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| `peak` GB | 7,54 | 7,73 | 8,11 | 8,86 |

Dốc **0,19/0,38/0,75 GB** cho Δ`ce_chunk` 256/512/1024 ⇒ đúng **3 buffer** `[ce_chunk, V]`
(3·256·65536·4 = 0,20 GB). Hệ số `×16` trong bản nháp là fudge, đã bỏ khỏi `memmodel.py` và `train.cu`.

Sáu điểm kiệu chuẩn sau P0-c, model vs đo: **5,68/5,68 · 5,96/5,96 · 6,53/6,53 · 7,66/7,66 ·
8,80/8,79 · 8,77/8,96** (hàng deploy, −2,1 %). α = **179u**, γ = **1u**, và hai số công bố ở §11
tinh chỉnh theo: **13B @ ctx 10240, S0 = 167,2 GiB** (was 168) và **trần 0,67 B** (was 0,65).
Hàng deploy đọc **8,96** thay cho 9,28 — 0,32 GiB vừa mất đúng bằng `L·u` của gradient boundary mà
P0-c cắt. Gate: `tests/plan_peak.py` (planner ≡ `build()` ≡ 90.760.704 params; bốn anchor ±8 %;
`plan=1` từ chối 13B trước `cudaMalloc` đầu tiên; mirror C++↔python cho cả 7 bậc) và
`tests/ckpt_peak.py` (Δ`peak`/layer == Δ`live`/layer + **1,00 u** ± 0,3 — tức đúng một buffer
`[B,T,C]` mỗi layer, không phải hai) đều đã nằm trong `make test`.

**Cập nhật sau P2a (06/11)** — cả sáu hàng trên đã tụt thêm, vì α không còn 179:
model/measured giờ **2,71/2,68 · 3,00/2,99 · 3,56/3,56 · 4,70/4,69 · 5,83/5,82 · 5,81/5,68**, tức
α = **77,7u** (γ vẫn 1; gate Δ/layer đo **4,90 − 3,83 = 1,07 u**, trong trần ±0,3). Hai số công bố
theo đó: **13B S0 = 148,9 GiB** và **trần ctx 10240 = 0,87 B**. Bộ fit đổi quy tắc: không còn "fit
trên hàng L=2" mà là *giá trị nhỏ nhất để không hàng nào bị dự báo thấp*, vì under-predict là hướng
khiến `peak=` duyệt rồi OOM; fit riêng L=2 cho 76,5 và làm hàng L=24 under 0,5 %.

### 12.5 Bốn cửa no-go

| cửa | ở | câu hỏi | nếu trả lời "không" |
|---|---|---|---|
| **G0** | trước khi **bật** P1 ở deploy (P1 đã xong, default tắt) | Kaggle host RAM còn free ≥ **8,67 GiB** fp32/rank (`ckpt_offload=1`), hay ≥ **9 GiB** nếu boundary xuống fp16? | chạy S4c thay S1 ⇒ **13B @ ctx 6144**, không phải 10240 |
| **G1** | sau P0 | planner tái lập 9,28 GiB @ deploy trong ±8 %? | mọi ô ở 12.1 là vô giá trị — đo lại rồi hãy code |
| **G2** | sau P2 | α đo được ≤ **45u** và parity `ckpt=block` vs `=op` xanh? | **S4 = 16,8 GiB** @10240, **13,1** @6144, **11,3** @4096 ⇒ ở ngưỡng 45u thì ctx 10240 **vẫn chưa vừa** (phải xuống α ~30 và khi đó vẫn 14,1 — xem 12.1); chốt được **ctx ≤ 6144** |
| **G3** | sau P3, **trước** P4 | int8 + SR + Adafactor đạt ≥ **113/500** ở 191 M? | **dừng §12.** 13B mà không phải 13B-của-recipe-này thì không phải đích |

**G1 ✅ QUA (04/11)** — với một ghi chú về thước: số 9,28 là `arena_peak` **trước** P0-c, và P0-c lấy
đi `L·u` = 0,32 GiB của nó, nên đích thật là **8,96**. Model ra **8,77 = −2,1 %**; năm hàng còn lại
±0,1 %; `plan=1` trên máy 12 GB từ chối 13B (**167,2 GiB**) trong vài chục ms mà chưa `cudaMalloc`.
Toàn bộ nằm trong `tests/plan_peak.py`, đã xanh và đã nối vào `make test`.

**G1 vẫn QUA sau P2a (06/11)** — đích thật di chuyển theo α: hàng deploy giờ đo **5,68**, model nói
**5,81 = +2,3 %**; năm hàng L=2…24 trong **+0,1…+1,2 %**; `plan=1` từ chối 13B ở **148,9 GiB**
(±8 % của cùng một thước, và lần này *không hàng nào* bị dự báo thấp — đó là điều kiện của bộ fit,
không phải kết quả ngẫu nhiên).

**G2 🟡 vẫn mở (07/11) — nhưng lần đầu α được đo *trên card*, và nó nói đích 45u chưa gần.** Hai điều
đọc được từ `runs/kaggle-scale16-t4.log` + `runs/kaggle-dp-p3-t4.log`:
- Engine báo **`alpha=77.7`** ở mọi nhánh T4 (`block live 0.53 GiB = (77.7 + L·gamma+resident=12) ×
  u=0,0059`), và `--peak` quy về **12,92 GiB = 45,4 %** của card cho nhánh deploy có `int8_master`.
  Đích của cửa là **α ≤ 45u**, nên cửa **chưa đóng**: phần còn thiếu là **P2b** (replay per-op), đúng
  như thứ tự đã chốt ở 12.5. Cái bản nháp từng đoán "trừ hết `L·gamma` thì α về ~30u" là **sai ở phép
  tính**: `L·gamma + resident` chỉ là **12u ở shape deploy** và **48u ở 13B** (`u=0,1084 GiB`), nên
  even γ=0 vẫn để lại α ~ 78 — phần sống nằm ở grad buffer + resident, tức P2a đã cắt và P2b sẽ cắt.
- `gamma=` là **key của `plan=1`** (xem dòng plan ở `runs/kaggle-dp-p3-t4.log:327`), không phải knob
  train: nó dịch hệ quy chiếu giữa "peak có trừ γ" và "peak không trừ γ". Caveat chung cho mọi bảng
  `--peak`: `u` là của **máy đang chạy** (0,0059 GiB ở deploy vs 0,1084 ở 13B), nên hai `--peak` trên
  hai shape/máy khác nhau không so trực tiếp được — hoặc ghi cả `u`, hoặc ghi cả hai số.

**G0 ✅ QUA (07/11, [`runs/kaggle-occ-g0-t4.log`](runs/kaggle-occ-g0-t4.log) leg 6m)** — kernel 5 phút
`mem=1 world=2`, shape `L12 D768 ctx=10240 mb=1 accum=3 opt=adamw`, **corpus thật trên card**
(`data=/kaggle/input/datasets/tritueviet/sow-math-add8m-data/math_add8m.bin`, không phải synthetic),
12 bước, host lấy mẫu ~0,25 s (57/61 mẫu):

| | off0 | off1 |
|---|---|---|
| min `MemAvailable` trong cả phiên | **28,85 GiB** | **28,83 GiB** |
| `VmHWM`/rank | 0,45 / 0,39 GiB | 0,68 / 0,62 GiB |
| delta host do đo được | — | **0,23 GiB/rank** (công thức `L·B·T·C·4` nói 0,35 ⇒ **0,66×**) |

Host Kaggle là **31,3 GiB `MemTotal`**, và hai rank *chung* một host, nên đích 8,67 GiB/rank quy về
**17,3 GiB cho cả hai** — `MemAvailable` thấp nhất đo được 28,83, tức **dư 11,5 GiB ngay cả khi tính
theo công thức bi quan**; theo số đo thật thì 13B chỉ cần ~5,7 GiB/rank ⇒ ~11,4 cho hai rank. P1 bật
được ở deploy, không phải xuống S4c. Ba điều đi kèm:
- **`/dev/shm` chỉ có 14,0 GiB tổng** (và 0,00 used khi chạy) — tức `offload_shm=1` *không* vừa nếu
  tính theo công thức (17,3 > 14,0), chỉ vừa theo số đo 0,66× (11,4 < 14,0). Default pageable là đường
  có room; đường pinned phải nhân correction trước khi bật.
- Tỉ lệ 0,66 là số **ngoại suy từ 125 M**, không phải từ 13B: engine offload *input sống của block*
  (x0/x1) chứ không phải `L·B·T·C·4` đầy đủ, nên hệ số phụ thuộc số tensor mà boundary mang theo.
  Ghi lại để không ai đọc nó thành "đã đo ở 13B".
- Phép đo này vô nhiễm với `data_warm`/`mmap` vì corpus đi qua page cache (reclaimable); cái làm
  `MemAvailable` tụt là offload buffer (anonymous), và đó chính là thứ được đo.

**Thứ tự đã chốt (06/11): P0 → P1 → P2a → P3 → P2b → P4**, và bản nháp "P2 rồi mới P3" bị chính số đo
của P2a bác. Ba lý do, xếp theo lực:

1. **G3 là cửa duy nhất có thể đóng cả §12, và nó không phải cửa bộ nhớ.** P2b thì mua 8,6 GiB bằng
   **+30–40 % GEMM vĩnh viễn** — tức trả bằng đúng thứ mà §11.6 đã chứng minh là bức tường thứ hai
   (13B/ctx10240 = 1097 s/bước). Đặt cược thời gian trước khi biết int8+SR+Adafactor có *train* được
   không là đảo ngược thứ tự của hai rủi ro.
2. **P3 không đụng activation, P2b đụng toàn bộ engine của P3.** α = 77,7 đứng nguyên trước/sau P3,
   nên giá tiền của P2b (8,6 GiB) không phụ thuộc P3 — nhưng **+30–40 % GEMM thì có**: sau P3, weight
   đọc 1 B/param, grad buffer biến mất, và `Weff` do dequant sinh ra mà replay per-op thì chạy lại
   chính dequant đó mọi lần. Đo P2b trước P3 là đo một con số sẽ phải đo lại.
3. **Ba item của P3 tự nó đã là 111 GiB; P2b là 8,6.** Bảng "giá từng đòn" ở 12.1 nói thẳng điều đó.

Đổi lại, P2b từ ô "tùy chọn, mua trần 1,34 B" thành **điều kiện tiên quyết của ctx 10240**: không có nó
thì S4 = 22,1, và không hàng nào của 12.1 vừa 14 GiB ở ctx dài. Xem 12.6 mục 5b.

### 12.6 Việc của tuần đầu, theo đúng thứ tự

1. ✅ **XONG** `src/train.cu` — `plan=1` thuần host + công thức 12.0 + `--peak` → **G1 qua**. Thành
   `count_params()`/`count_muon_elems()` (`src/model.cu`, có drift-check trong `build()`), `struct Budget`,
   `adafactor_state_bytes()`, `print_plan()` và bảy khoá `peak/alpha/gamma/w_bytes/g_bytes/weight_shards/adafactor`.
2. ✅ **XONG** `src/model.cu` `backward_ckpt` — **−8,7 GiB, 3 dòng**, phép đo rẻ nhất xác nhận §11.2 điều 2.
   *Cơ chế thật khác bản nháp:* không phải `out->grad` (buffer đó `arena_free_after()` giải phóng ngay trong
   iteration) mà là **`ck_b[i]->grad`** — lá chỉ nhả grad ở `ckpt_release()`, nên một step giữ `L` buffer
   `[B,T,C]`. Sửa = trao tay (`out->grad = ck_b[i]->grad`) thay vì copy; copy D2D cũng biến mất theo.
3. ✅ **XONG (07/11) — G0 QUA.** Kernel 5 phút `mem=1 world=2` đã đẩy và đã đo
   (`tritueviet/sow-math-22-occ-g0-t4`, leg `6m`): `MemAvailable` thấp nhất **28,83 GiB** trên host
   31,3 GiB, delta offload **0,23 GiB/rank** đo được (= 0,66× công thức). Đích 17,3 GiB cho hai rank
   vừa thừa. Số + ba điều kiện kèm theo (nhất là `/dev/shm` chỉ 14,0 GiB tổng ⇒ `offload_shm=1` không
   vừa theo công thức) ở **12.5 G0**. P1 vì thế được phép bật theo shape ở deploy.
3b. ✅ **P1 đã xong phía engine** (05/11, suite xanh 06/11) trong lúc chờ G0: `ckpt_offload=1` + gate
   `tests/ckpt_offload.py` — `make test` **exit 0**, cả 13 bước của target `test:` (gradcheck, ckpt_equiv,
   ckpt_peak, ckpt_offload, plan_peak, muon_check, muon_resume, muon_dp, phases, lr_schedule, dp_overlap,
   dp_teardown, vocab_map) — **15 từ 07/11**: `int8_master.py` thêm 06/11 và `adafactor.py` thêm 07/11
   (danh sách trong ngoặc cố ý giữ nguyên như hôm 05/11; nó thiếu chính `int8_master.py`, xem P2a *Suite*).
   Default **tắt**, vì 12.2 đo ra +10,9 % ở C768 nhưng chỉ **+1,8 %** ở C4736
   (tỉ lệ chi phí/compute ~ 1/C) ⇒ bật theo shape, không bật trắng án.
4. ✅ **XONG (07/11) — và cả bốn câu trong bản nháp này đều sai ở chỗ này chỗ kia.** `PTXASV=1` vào
   `Makefile` (SROW-53), `[occ]` vào harness (`--set occ=1`, hỏi driver bằng
   `cudaOccupancyMaxActiveBlocksPerMultiprocessor` — không phải ước từ register), cả hai chạy trên T4
   trong `runs/kaggle-occ-g0-t4.log`. Số thật:
   - **Card là Tesla T4 40 SM**, không phải 16 (cc 7.5, 1024 thread/SM, 16 block/SM, 65536 reg/SM).
     "16 SM của T4" là nhầm với TU117; đổi số đó làm mọi con số block/SM *tụt*, nên nó không cứu được
     kết luận bên dưới.
   - **fwd không spill**: `wkv7_fwd<64,16>` = 102 reg/thread, 0 B stack, 0 B spill, 1280 B smem ⇒
     **8 block resident/SM**. Phỏng đoán "192+ register ⇒ gần như chắc chắn spill" chỉ đúng với
     **bwd**: 255 reg, 128 B stack, **256 B spill store / 128 B spill load**/thread, 2304 B smem ⇒
     **4 block/SM**. (Trên 3060 cùng hình: fwd 111 reg/0 spill, bwd 255 reg/312 B store/180 B load.)
   - **Occupancy**: 24 block ở shape deploy = **0,60 block/SM = 38 thread/SM ≈ 3,7 %**; 13B (H=74, B=1)
     = 74 block = **1,85 block/SM = 118 thread/SM ≈ 11,5 %**. Lấp cap fwd của T4 cần 8×40 = **320 block**,
     tức `H·B = 320` — ở B=1 là C=20480, không tồn tại ở bất kỳ rung nào của 12.1.
   - ⇒ Kết luận bản nháp "**ở 13B kernel không còn đói nữa**" là **sai**, và sai vì nó chia 74 block
     cho 16 SM rồi so với một ngưỡng tưởng tượng. `grid(H,B)` không đổi theo L *và* theo T, nên 13B vẫn
     đói: nó chỉ đói *ít hơn* 3060 ở shape deploy (11,5 % vs 3,7 % thread) chứ không hết đói. Động lực
     "#1 chỉ có 24 block" của §C1 **không phải** artifact của model nhỏ, và việc của C1 không phải chỉ
     là 20.480 barrier — nó là **thêm một trục song song**, vì hai trục hiện tại (`H`, `B`) đều bị chính
     mô hình chặn. §C1 đã viết lại theo số đo.
5. ✅ **XONG một phần lớn hơn bản nháp, và đi đường khác (06/11):** thay vì prototype per-op ngay,
   việc đầu tiên là **dựng probe `SOW_OP_LIVE=1`** để xem 179 u nằm ở đâu — vì `peak − graph` chỉ cho
   một con số, không cho một cơ chế. Probe trả lời ngay: **114/179 u là grad buffer của đi bộ backward,
   không phải activation**, và thứ phải làm là *nhả buffer đã dùng xong* chứ không phải replay nhỏ hơn.
   Kết quả: α **179 → 77,7**, 13B S0 **167,2 → 148,9 GiB**, ~10 dòng trong `run_walk`, không đổi đơn vị
   replay, không tốn thời gian đo được. Chi tiết + bằng chứng mutant ở **P2a** (12.2).
   5b. ✅ **ĐÃ CHỐT (06/11): P3 trước P2b** — theo ba lý do ở 12.5, và kèm một phát hiện sửa bảng: mọi
   hàng int8 trong `LADDER` tự pins `alpha=30`, nên **P2b là điều kiện tiên quyết của ctx 10240** chứ
   không phải đòn tùy chọn (không có nó thì S4 = 22,7 @10240 / 16,7 @6144, chỉ ctx ≤ 4096 vừa ở 13,7).
   Giá +30–40 % GEMM của nó phải đo **sau** P3, trên engine đã đổi storage.
   5c. ✅ **P3 item 1 đã code xong + gated (06/11)** — nhưng gate mà bản trên dự định ("forward bước 0
   bằng nhau tuyệt đối") là **sai**, và sai ở đúng chỗ thiết kế: scale theo mean không có bất động điểm.
   Layout dựng thật = `SowQW` per-row `absmax/127` + ternary tại forward, gate đổi thành *idempotence
   từng byte* (xanh: `codes_diff=0`) và *giá đo được* (0,68 % mức ternary). Chi tiết + ba lỗi gate bắt
   được ở **12.2 P3 item 1**.
   5d. ✅ **Nửa sống của item 2 đã xong cùng ngày (06/11): 2a — dither chống deadlock sub-quantum.**
   `tests/int8_master.py [shadow]` đo 12/16 ma trận đứng yên hoàn toàn khi update < quantum ⇒
   **item 1 và item 2 phải ship cùng lúc**. Cách trả: `k_tern8_encode` cộng một dither cố định theo vị
   trí trước khi làm tròn, nên một update `δ` code dịch đúng `δ` frac phần tử thay vì bị bỏ; nghiệm thu
   `moved == hết` đạt **24/24** (arm `int8_sr=0` vẫn 12/24, chứng minh knob chứ không phải run),
   `[roundtrip]` vẫn byte-identical nhờ margin `|d| <= 0,5·(1-2^-12)`. Chi tiết + hai mutation test ở
   **12.2 P3 item 2**.
   5e. 🟡 **Còn lại của P3 theo đúng thứ tự: ~~3 Adafactor (−25,4 GiB)~~ ✅ 07/11, rồi P2b, rồi 2b-ii, rồi P4.**
   **Cập nhật 07/11 — item 3 đã code + gate xanh** (`tests/adafactor.py` 16/16, `gradcheck [adaf]` ba mutant
   bị bắt, và `plan=1` tự in Δ **−25,43 GiB/rank** ở shape deploy: 148,90 → 123,47). Hai refusal mới
   (`grad_stream=1+opt=adafactor`, `int8_master=1+world>1`) nằm trong gate đó; **refusal thứ hai đã gỡ
   (07/11, mục 5g): weight exchange chở `SowQW` nên `int8_master` chạy được ở `world=2`**, và thứ vào
   chỗ nó là refusal **`grad_stream=1 + world>1`** — mailbox mà ZeRO-1 dùng để gửi grad trung bình *chính
   là* buffer mà 2b-i cắt bỏ, tức hai knob loại nhau ở cấp kiến trúc (điều kiện 3 của 12.2 mục 2b; câu
   trả lời là 2b-ii). (2b-i đã code 06/11 và gate xanh 07/11 — xem 12.2 P3 item 2b; −49,5 GiB chỉ về đích ở 2b-ii.) Lưu ý 2b chỉ ăn hết số byte của nó khi đi cùng item 3, vì Newton-Schulz của
   Muon cần cả ma trận (**§D3** mục 2) — nên nếu muốn thấy số trước, làm 3 trước 2b cũng không đổi
   kết luận, nhưng 2b là đòn rẻ hơn về số học (nó không đổi optimizer, **và ở đây "không đổi quỹ đạo
   train" là một claim sai, xem 5f**).
   5f. ✅ **2b không phải một bước, và claim "2b không đổi quỹ đạo train" bị chính code bác (06/11)**
   — nhánh 2b-i của nó đã code + gate xanh (07/11); phần ⬜ còn lại là 2b-ii, đúng như hai bullet dưới.
   Ba điều kiện đọc ra từ engine nằm ở **12.2 P3 item 2b**; cái kết luận ở đây là về **thứ tự**:
   - Phép stream chỉ vô hại về thuật toán ở `accum=1`. Mọi hàng của 12.1 và mọi phép đo ctx 10240
     (§10.2: `mb=1 accum=3`) chạy `accum>1`, mà vòng bước lại xen kẽ fwd/bwd theo micro-batch
     (`train.cu:1367`, and the release hook at `1391-1394`) ⇒ "áp master ngay trong lát" biến một bước tích luỹ thành `accum` bước
     inner-loop. Không phải sai số, mà là **một thuật toán khác**, và nó đổi luôn điều kiện mà
     `train.cu:1391-1394` đã ghi cho DP release.
   - Nên 2b tách thành **2b-i** (`accum=1, world=1, optimizer elementwise`: cơ chế + số byte, từ chối
     `rc=2` với muon/accum>1/world>1) và **2b-ii** (shape deploy). 2b-ii cần **hai** tiền đề chứ không
     một: item 3 (Adafactor, để update là elementwise) **và** hoặc P2b (replay per-op) hoặc một bản sao
     codes đóng băng (+1·P, chỉ còn −36 GiB thay vì −49,5, thêm một lần copy toàn weights mỗi bước).
   - **Thứ tự chốt: 2b-i → 3 → P2b → 2b-ii → P4.** Lý do 2b-i đứng trước dù nó không phải shape deploy:
     nó là đơn vị rẻ nhất tạo ra (a) một cơ chế slice-GEMM + requant-theo-lát đã chạy và (b) một **số
     byte đo được** cho cái mà 12.1 bán là −49,5 — còn "lát có đúng không" thì đo ở `accum=1` mới sạch,
     vì ở `accum>1` mọi chênh lệch đều lẫn với đổi thuật toán. P2b vẫn đứng trước 2b-ii đúng như 12.5
     từng lập luận (đo P2b sau P3 để khỏi phải đo lại), và 12.5 đã độc lập chứng minh P2b là **tiền đề
     của ctx 10240** chứ không phải đòn tùy chọn — nên việc 2b-ii phải chờ nó không thêm chi phí nào.
   5g. ✅ **P3 item 4 (07/11): weight exchange của ZeRO-1 chở `SowQW` — `int8_master` chạy được ở
   `world=2`.** Ba thay đổi, và cái thứ tư là một refusal thế chỗ:
   - `src/ddp.cu window()` — với lá quantised, phase weights **không** copy 4 B/param nữa mà copy
     `c` byte codes (`t->q + eo`) cộng `nr` scale fp32 (`t->qs + r0`, `r0 = eo/cols`), nên một slice
     giữa hàng không cần đọc cả tensor. `emitted` đếm theo word và **nhỏ hơn** fp32, nên window không
     bao giờ overflow — trừ một span 1 phần tử cần `ceil(1/4)+1 = 2` word; `SLOT_SLACK = 64` trả chỗ
     cho đúng hai piece chạm ranh window có thể ngắn thế (comment trong code chứng minh nó là hết luận
     điểm, không phải hết chỗ).
   - Phase **grad vẫn 4 B/param vô điều kiện**: engine giữ `grad` fp32 cho master int8, và `train.cu`
     ép **mọi** lá quantised vào `whole` (cùng một predicate với Muon/Adafactor, vì `tern8_takes`
     chính là `muon_takes` — thêm một `||` chứ không thêm vòng lặp, nếu không `align_cut` sẽ quét trùng
     span). Không có `ddp::exchange` nào đọc `t->q` phía grad.
   - Refusal `int8_master + world>1` gỡ; thay bằng refusal **`grad_stream=1 + world>1`** (xem 5e).
   - Gate mới `[dp]` trong `tests/int8_master.py`: run 2 bước `int8_master=1 world=2 dpcheck=1`, rồi đối
     **bit-for-bit, không tolerance** giữa (a) checkpoint ver-3 của rank 0 giải mã bằng numpy
     (`codes × scale theo hàng`) và (b) dump fp32 của `dpcheck` ở cả hai rank. Đây là phát biểu mà các
     arm Muon_dp không làm được, vì dump fp32 của chúng đến từ hai thứ tự cộng khác nhau. Kèm cut
     constraint (không ma trận quantised nào cắt ngang) và dòng `[dp] weight phase carries int8
     masters: this rank ships A MB instead of B, receives C instead of D per phase`.
   - **Dòng chẩn đoán đó từng im lặng, và lý do là một sự thật về shard chứ không phải về printf.**
     Bản đầu chỉ đọc `packed_peer_bytes()` — chiều **nhận**. Ở phép chạy midpoint
     (`runs/kaggle-g3-rehearse-t4.log`, nơi leg `5d` còn bỏ rơi `zero_cut` — xem 5h), `model.cu` đăng ký
     params theo thứ tự *blocks → emb → head → ln_out*, nên cut giữa vector flat cho
     `own [0,95.542.272) peer [95.542.272,191.084.544)` và log `[ddp] ... 399+4 pieces` nói peer range
     chỉ có **4** piece = đuôi của `emb` + `head` + `ln_out.weight` + `ln_out.bias`. Tức **toàn bộ 72 ma
     trận quantised (84.934.656 param) nằm ở phía rank 0**, và phía rank 0 *nhận* thì nguyên fp32 →
     `pack == fp32` → điều kiện in không bao giờ đúng, trong khi chính run đó đang chở mã int8. hai log
     card (`runs/kaggle-int8-dp-t4.log`, `runs/kaggle-g3-rehearse-t4.log`) vì thế không có dòng nào mà
     engine vẫn packing đúng.
     Sửa: thêm `ddp::packed_own_bytes()` và in **cả hai chiều**; `gather_weights()` send `g_own` /
     receive `g_peer` nên chúng là hai hướng giao thông khác nhau, không phải hai cách gọi một số.
     Ở cut midpoint đó, số suy ra từ cấu trúc (chờ card in ra để xác nhận): gửi
     `84.934.656 + 4·110.592 + 4·10.607.616` = **122 MiB thay vì 364 MiB**, nhận vẫn 364 — gather một
     bước **486 MB thay vì 728 MB (−33 %)**, rank 1 gương ngược lại.
   - **Còn ở `zero_cut=ns` mà G3 dung thi DA co so** (`runs/kaggle-g3-rehearse2-t4.log`, 330 s card):
     engine in `this rank ships 51 MB instead of 172, receives 435 instead of 556 per phase`. ns dời cut
     từ 95.542.272 xuống **45.207.552** -- "36 of 72 matrices and 50,0% of the Newton-Schulz cost to rank
     0", `196+206 pieces`, 279 window steps -- nên chieu *gui* cua rank 0 dung la phan int8 cua no: 36 ma
     tran ~ 42,5M codes + scales + 2,7M la fp32 ~ **53 MB**, khop 51. Chieu nhan 435 thay vi 556: phia
     peer giu 36 ma tran con lai (~ 42,4M codes, 456 MB) nam giua 103,5M fp32. Tong moi phase **728 ->
     486 MB = 1,50x**, `xchg reduce 81..101 + gather 70..77 ms`. Do la so cua `owned_elems()`/
     `total_elems()` ma engine tu in, khong phai phep nhan cua toi.
     Chua dong: gate `[dp]` bit-for-bit cua `int8_master` tren card -- no chay `world=2` o cut mac dinh
     (midpoint), tuc cat giua head va *co* ma tran cat ngang, cai ma `muon_dp` tung FAIL -- mong
     `sow-math-22-suitefix3-t4` (ban 3x chay tung gate).
   - **Số trên card** (`runs/kaggle-int8-dp-t4.log` leg 8, L12/D768 = 125 M, ctx 1024, 2× T4, 12 bước):

     | nhánh | plan GiB/rank | kt/s | peak GiB |
     |---|---|---|---|
     | `dp_adamw` (fp32) | 3,07 | **4,06** | 2,91 |
     | `dp_adaf` (fp32) | 2,37 | **3,99** | 2,19 |
     | `dp_int8_w2` (int8+adaf) | **2,13** | 3,49 | 1,96 |
     | `dp_int8_adamw_w2` (int8+SR+adamw) | **2,84** | 3,41 | 2,67 |

     Tức: **đúng −0,24 GiB/rank** như `plan=1` báo trước (84.934.656 param quantised, 0,32 → 0,08 GiB),
     peak VRAM cũng giảm theo (2,19 → 1,96), và **giá là 12,5 % (adaf) / 16,0 % (adamw) throughput ở
     phép đo 12 bước**. Con số đó chưa phải số G3: 12 bước trên corpus-đã-warm, re-encode chỉ phủ số
     hàng thực sự đổi, nên tỉ lệ này có thể thay đổi theo lr và theo T — nó chỉ nói "không free".
   - **Tám lỗ harness mà chính vòng push này bắt được**, ghi lại vì mỗi cái làm một claim trong PLAN
     từng sai mà không ai biết:
     1. **`suite=1` không bao giờ tải các gate nó chạy.** `render()` gọi `build_blob(do_eval)` mà không
        truyền `suite`, nên blob chỉ có 4 file gate; `make test` trên card chết ngay ở
        `python3 tests/ckpt_peak.py: can't open file` và **không bao giờ tới** `muon_dp`, `int8_master`,
        `adafactor`… bằng chứng: `runs/kaggle-int8-dp-t4.log:629` và `runs/kaggle-occ-g0-t4.log`. Mọi
        câu "suite xanh trên T4" trong PLAN/runs vì thế chỉ đúng tới `ckpt_equiv`, và file
        `runs/kaggle-suite-t4.log` được cite mà không tồn tại trong repo. Sửa: `build_blob(do_eval,
        suite=cfg["suite"])` (+153 KB gate → kernel 0,437 MB, vẫn dưới 1 MB vì blob không kèm README).
        **Lần sửa đó chưa đủ, và lỗ thật của nó là một loại khác**: blob load *danh sách gate*, không
        load *helper mà gate import* — `tests/smub.py` (decoder SMUB mà `muon_dp.py` và `muon_resume.py`
        `sys.path.insert` rồi import) vẫn không được gói, nên `make test` trên card chạy được 6 gate rồi
        chết ở `Makefile:53` với `ModuleNotFoundError: No module named 'smub'`; `muon_dp`, `int8_master`,
        `adafactor`, `phases`, `lr_schedule`, `dp_overlap`, `dp_teardown`, `vocab_map` vẫn không chạy
        (`runs/kaggle-suitefix-t4.log:700`). `EXTRA_GATES` nay kèm nó, và lesson tổng quát: danh sách
        file của blob phải tính theo **dependency closure của `make test`**, không theo tên mục tiêu.
     2. **Đường dẫn `../2.1/sow-math/scripts/kg.py` chỉ đúng khi CWD là dự án**; shell ở
        `/home/wall/project/ai/sow-v2.0` làm `python3: can't open file` và một lệnh status tưởng như
        Kaggle trả về rỗng. Dùng đường dẫn tuyệt đối.
     3. **`kg.py log` chỉ cho tail** — không đủ để đọc `make test` hay leg `6i`. `kg.py output` cho
        `kernel.log` đầy đủ (94 KB/78 KB), và đó là thứ nên lưu vào `runs/`.
     4. **`make` không theo dõi thay đổi flag.** `PTXASV ?= 1` đã là default trong Makefile nên bảng
        ptxas in ra từ leg build đầu; nhưng nếu một leg *sau* gọi `make` với `PTXASV=0` (hoặc ngược)
        thì không có gì được build lại và log in đúng hai dòng `0 bytes gmem` — đọc bảng ở **leg build
        đầu tiên**, đừng đọc ở leg test.
     5. **Leg đo RAM mà không truyền `data=` thì engine chạy synthetic**, và phép đo G0 mất nghĩa vì
        phần mmap corpus không hề tồn tại trong footprint. Nay leg `6m` luôn có corpus (`dargs` của
        harness, fallback `--dataset` mount → `hf_token` → `--kernel-source`), kèm `VmHWM` per-PID lấy
        qua `/proc/<pid>/status` vì `awk` của `free` cắt cột GB thành số nguyên (31,3 GiB hiện ra là 31).
     6. **Card trông như bị chiếm sau `make test` — triệu chứng thật, còn nguyên nhân thì bản kế đã
        bác một nửa.** Trong `runs/kaggle-suitefix-t4.log`, leg `3c` chết với
        `alloc … device free 0,009 / 14,562 GB` dù engine của chính nó chỉ reserve **0,688 GB**, và leg
        `3d` — shape `n_layer=2`, 0,74 M param, ctx 64 — in `vram 13,90 GB`. 13,9 GB là footprint của
        một run ctx 10240, tức đúng cỡ `ckpt_peak`/`ckpt_offload` vừa chạy xong trong leg `3x`; gate
        cuối danh sách tên là `dp_teardown` vì chuyện này đã từng xảy ra, và leg đó chưa kịp chạy.
        Chưa kết luận được gate nào bỏ sót child — harness nay in `nvidia-smi --query-compute-apps` +
        `ps -C sow_train` ngay sau leg `3x` để log kế tiếp gọi tên nó (theo `out_dir`), thay vì để
        người đọc suy ra từ một gate vocab_map không liên quan. Hệ quả thực dụng: **một suite kernel đỏ
        ở leg `3c`/`3d` chưa phải bằng chứng gate đó hỏng** — đọc `free` của card trước khi đổ cho gate.
        **Cập nhật từ `suitefix2`**: triệu chứng không tái hiện — probe in ra card trống và `3c` xanh
        36/36. Lời giải thật nằm ở lỗ số 8: một `cudaMemGetInfo` fail, không phải training lạc loài.

     7. **Leg rehearsal không nhận `zero_cut`, nên nó diễn tập một cut khác cut mà run thật sẽ dùng.**
        cfg nói `train_zero_cut=ns`, dòng lệnh 5d không có knob đó (chỉ leg 5/5g ghép `zc`), và log vẫn
        in ra một `[ddp] own [...]` trông hoàn toàn hợp lý — lần này là midpoint. Không có gì đỏ cả, và
        "rehearsal xanh" đã được ghi vào PLAN như bằng chứng cho G3 trước khi ai đó đem `399+4 pieces`
        ra đối chiếu với cái cut mà ns chọn. Lesson: **một knob mà leg A đọc thì mọi leg diễn tập A
        phải đọc**, và bằng chứng là *dòng lệnh* trong log chứ không phải `[cfg]` ở đầu log.

     8. **Một gate chết trong `make test` ăn luôn tám gate sau nó.** Cả hai kernel suite đều dừng ở gate
        7 (`muon_resume`) và `make` chỉ trả một exit code, nên `int8_master` — cái gate mà kernel được
        push ra để lấy số — không kịp in một dòng nào. Leg `3x` nay parse danh sách ngay từ
        `make -n test` (Makefile vẫn là nguồn sự thật; `sys.exit` nếu parse ra < 10 gate, để một lần
        đổi recipe không biến suite thành một subset im lặng) rồi chạy **từng gate một**, và in occupant
        của card tại đúng lúc gate đỏ thay vì ba leg muộn.
        **Đính chính cho lỗ số 6**: lần thứ hai (`sow-math-22-suitefix2-t4`, 569 s) probe sau leg `3x`
        in ra **không có process nào**, và leg `3c` chạy xanh **36/36** — triệu chứng "13,9 GB lạ" không
        tái hiện, nên đừng kể nó như một sự thật đã dựng. Cái giết suite thật là
        `device free 0,000 / 0,000 GB` ở arm resume của `muon_resume`: arm `steps=15` vừa save
        `ckpt_last.pt.mub` xong, arm nối tiếp nhận SIGABRT (rc=-6) với một request nhỏ xíu. Cả ba con số
        bằng 0 nghĩa là `cudaMemGetInfo` cũng lỗi — **không có context, không phải card đầy**. Engine
        nay in số byte thật của request + một dòng riêng khi `cudaMemGetInfo` fail, để hai chuyện đó
        không còn đọc nhầm vào nhau; vì sao context mất thì chưa kết luận, và nó vẫn chặn 7 gate
        (`muon_dp`, `int8_master`, `adafactor`, `phases`, `lr_schedule`, `dp_overlap`, `dp_teardown`)
        chưa từng chạy trên T4.

   5h. ✅ **Rehearsal của G3 (07/11): resume một master int8 ở `world=2` không mất state nào** — cái
   rủi ro duy nhất của hai phiên 22 h mà chưa phép đo nào chạm tới. `runs/kaggle-g3-rehearse-t4.log`
   leg `5d`, đúng shape deploy (L12/D768/V65536 = 191.084.544 param, `micro_bsz=2 ctx_len=1024
   accum=3 grad_ckpt=1 data_warm=1 world=2 opt=adamw int8_master=1 int8_sr=1 grad_stream=0`), bốn arm:
   `ref` 40 bước, `ref2` 40 bước (control), `split` 15 bước rồi save, `resume` nối tới 40.
   - **FLOOR** `ref` vs `ref2`: max |dloss| = **0,0429**. Hai process *cùng một command line* trên 2× T4
     đã khác nhau tới thế vì GEMM fp32 không bit-reproducible giữa các process; không có con số đó thì
     "0,0156 sau resume" là một thành tích không có đơn vị.
   - `ref` vs `split` (bước 1..15, chưa cắt): 0,0001. `ref` vs `split+resume` (16..40): **0,0156 =
     0,4× floor**, và **bước 16 — bước đầu tiên sau cú cắt — là 0,000000**. Một state bị mất sẽ nhảy
     ngay dòng đó; độ lớn tăng dần về sau là quỹ đạo khuếch đại fp32, không phải checkpoint thiếu.
     Không bước nào vượt `4× floor = 0,1716`, control cũng vậy.
   - Cơ chế nhìn thấy thẳng trong log: `[resume] rank 0 optimizer shard 399/399 slices from
     ckpt_last.pt.r0.swod, adam_step=15` và `rank 1 ... 4/4` — shard optimizer là file **theo rank**
     (đúng 399/4 piece mà `align_cut` chia), và `.dsam.r0` khôi phục 45 lời gọi `sample()` = 15×accum
     nên không có replay dữ liệu.
   - Một chi phí không có trong plan: **bước đầu sau resume `xchg 621+56 ms`** so với 78+62 ms của cùng
     bước đó ở `ref`. Một lần duy nhất, không lặp lại, nằm ở phía reduce — đúng chỗ staging region vừa
     phải trả lại `cudaHostRegister` + page-cache cho một tập tensor mới. Không đủ để đổi thiết kế,
     nhưng đủ để nói **đừng đo throughput ở một run nối từ checkpoint**.
   - **Và một lỗ harness mà chính phép đọc lại log này mới thấy (lỗ số 7): leg `5d` không truyền
     `zero_cut`.** cfg của phiên rehearsal là `train_zero_cut=ns`, nhưng dòng lệnh 5d dựng từ `base`
     không có knob đó, nên bốn arm trên chạy ở **cut midpoint** — `own [0,95.542.272)` là total/2 chính
     xác, không phải biên ma trận mà ns chọn. Parity ở trên vì thế là parity của *một cut gần đúng*,
     không phải cut G3 sẽ dùng; shard file layout (399/4 piece, `.swod` per-rank) là hàm của cut. Sửa:
     `base` nay ghép `zero_cut=` như leg 5/5g, và một phiên `dpres` nữa ở đúng cfg G3 (~7 phút card) là
     thứ dựng lại con số này trên cut thật **trước** khi nộp 22 h.

   5i. **Rehearsal da chay lai tren cut that (07/11, `runs/kaggle-g3-rehearse2-t4.log`, 330 s card)** --
   dung cfg cua hai nhanh G3 (`train_opt=adamw int8_master=1 int8_sr=1 grad_stream=0`, `world=2`,
   `zero_cut=ns`, L12/D768/V65536), bon arm `dpres` (ref / ref2 control / split-save 12 / resume 13..30).
   Ket qua **tot hon** lan do o midpoint tren moi chieu: floor `ref` vs `ref2` = **0,0037** (so 0,0429,
   chat hon 11,6 lan -- cat ns dat 36 ma tran NS-nang vao cung mot rank nen hai process it lech nhau hon),
   pre-cut 0,0001, post-resume max **0,0009 = 0,2x floor** (so 0,0156 = 0,4x), **buoc 13 -- buoc dau sau
   cu cat -- = 0,000000**, va `limit 4x floor = 0,0148` khong buoc nao vuot o ca hai canh tranh. Shard
   `.swod` 361 MB (r0) vs 1.167 MB (r1) dung ty le 45,2M/145,9M cua cat ns, tuc file layout lech nhau la
   hanh vi dung, khong phai lech checkpoint. **Ranh G3 (risk duy nhất còn lại) đã đóng trên nước đo thật**;
   `dpres` la nuoc do ctx 1024/30 buoc nen no kiem chung cai mac xe (resume int8 o world=2), khong phai
   nuoc 22 h.
### 12.7 Điều §12 không hứa

Không có hàng nào ở 12.1 tồn tại mà không viết lại storage + backward (P3), và P3 đổi **mọi** thứ đã
được kiểm chứng bằng 118/500: optimizer, dtype master, cách grad chảy, cách checkpoint đọc/ghi.
α = 30u là **đích kỹ sư**, chưa có một phép đo nào trên engine này ở mức đó — số đo thật hiện có là
**77,7u** (P2a; trước đó 179u sau P0-c, và 185u trước nữa). Và **14,1 GiB/rank** ở S4 (α=30) là
**−0,1 GiB so với mức trói 14**, tức chưa có margin nào cho `cudaGraph` + fragmentation: trên thực tế
nó cần thêm một đòn (S4b: α=20 ⇒ 12,2, margin 1,8) hoặc hạ ctx thì mới chạy, không phải con số để ký
hợp đồng.
