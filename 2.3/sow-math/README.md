# sow-math 2.2 — engine train C/C++/CUDA thuần (port của nhánh fp32-eager 2.1)

Viết lại **nguyên nhánh fp32-eager** của [`2.1/sow-math`](../../2.1/sow-math) thành engine C/C++/CUDA
độc lập, tham khảo cấu trúc [`kong13661/rwkv.c`](https://github.com/kong13661/rwkv.c): tensor arena +
autograd ngược, kernel CUDA tự viết, cuBLAS cho GEMM, AdamW + vòng lặp train trong một binary.
**Không PyTorch lúc chạy** — chỉ có `libcudart` và `libcublas`.

Vì sao đúng nhánh fp32: Tesla T4 (sm_75) **không có tensor core bf16**, nên 2.1 trên T4 luôn bị ép về
fp32-eager. Đó vừa là đường chạy thật trên T4, vừa là *reference parity* của 2.1 — port nó thì
một đường đo được cả hai.

```
src/   core.cu/.h    arena tensor, autograd (run_walk/free_step), caching allocator, cuBLAS gemm
       ops.cu/.h     layernorm/groupnorm/time_shift/l2norm/recurrence-adapter/ternary/CE+L2Wrap
       wkv7.cu/.h    WKV-7 chunked recurrence, fwd + bwd, template <N=64, CHUNK=16>
       model.cu/.h   build/init, forward, backward_ckpt (checkpoint theo block), checkpoint v2
       adamw.cu/.h   AdamW fp32, 3 nhóm tham số, gnorm toàn cục trước clip, **ZeRO-1 shard theo rank**
       muon.cu/.h    Muon: momentum + Newton-Schulz 5 vòng trên ma trận 2-D, state ở file .mub, và
                     dưới world=2 sở hữu theo CẢ MA TRẬN (rank chỉ cấp buffer/NS cho phần của mình)
       ddp.cu/.h     data-parallel 2 rank KHÔNG dùng NCCL: /dev/shm + cudaHostRegister, reduce-scatter
                     gradient → Adam trên shard của mình → all-gather weights, barrier theo phase;
                     `align_cut` dời điểm cắt phẳng ra khỏi mọi ma trận Muon khi có tensor phải nguyên vẹn
       data.cu/.h    mmap .bin uint16 (cùng format corpus với 2.1) + fallback synthetic
       train.cu      CLI `key=value`, schedule lr, log/csv, bench, plan, dump-parity
tests/ gradcheck.cu  finite-difference từng kernel fwd/bwd + test ternary
       ckpt_equiv.py checkpoint save/resume có tái tạo đúng gradient + quỹ đạo loss
       parity_py.py  replay micro-batch đã dump bằng 2.1 fp32-eager, diff loss/hidden/grad
       run_parity.sh gate parity một lệnh
       muon_check.py NS của engine == công thức reference, từng phần tử, + phổ giá trị kỳ dị
       muon_resume.py vòng đời .mub (save/load/guard) + vị trí dữ liệu khi resume
       muon_dp.py    Muon trên world=2: align_cut, sở hữu theo ma trận, .mub.rN, world=1 -> world=2
       smub.py       decoder .mub DUY NHẤT (ver 1 + ver 2), đi hết file và đòi không dư byte
       phases.py     cổng của bảng phân tách bước `phases=1`: phủ kín ms/bước, barrier đều nhau
       dp_teardown.py một rank chết (từ chối resume / SIGKILL) thì CẢ HAI dừng, /dev/shm sạch
tools/ sowc2pt.py    checkpoint SOWC của 2.2 -> .pth để 2.1 chấm điểm (sow_math_eval.py)
scripts/kaggle_t4x2.sh  nước đi trên Kaggle 2x T4 (một rank train + một rank chấm)
scripts/kaggle_push.py  sinh + push kernel Kaggle một file (nguyên cây C/C++/CUDA đi theo dạng blob)
scripts/dpcheck.py   cổng đối chiếu world=2 vs world=1, tolerance đo từ nhiễu run-to-run
runs/                log NGUYÊN VĂN của mọi phép đo (T4 + 3060) — xem runs/README.md
PLAN.md              review của src/ + lộ trình tăng kt/s và nâng scale 4B–13B @ ctx_len 10240
```

## Build

```sh
export PATH=/usr/local/cuda-12.4/bin:$PATH   # CUDA 12.4, không nằm trong PATH mặc định
make SM=86            # RTX 3060 (mặc định)
make SM=75            # Tesla T4 (Kaggle) — kiểm tra SASS: cuobjdump -lelf build/sow_train | grep sm_75
make test             # gradcheck, ckpt_equiv, muon_check, muon_resume, muon_dp, phases, dp_teardown
#                     (một card, không cần corpus — dp_teardown diễn tập hai rank trên chính card đó)
```

Chỉ cần `nvcc -std=c++17 -O3` + `-lcublas -lcudart`. **Không** `-lcuda`: engine chỉ gọi runtime API,
mà image Kaggle (CUDA 12.8) có `libcuda.so.1` của driver nhưng không có symlink cho linker — thêm
`-lcuda` là chết bước build ngay trên đó (đã đo, xem mục Kaggle).
`SM=75,86` không phải lựa chọn — một arch mỗi lần build (Makefile dùng `-gencode` đơn).

## Chạy

```sh
./build/sow_train data=/path/math_add8m.bin out_dir=out ctx_len=1024 micro_bsz=2 \
                  accum=3 grad_ckpt=1 ce_chunk=256 steps=0 save_every=500
./build/sow_train plan=1 n_layer=24 n_embd=2048 grad_ckpt=1   # in ngân sách VRAM, không cấp phát

# data-parallel 2 rank + ZeRO-1: một lệnh, engine tự fork rank 1 và tự ghép hai device
./build/sow_train data=... world=2 micro_bsz=4 ctx_len=512 grad_ckpt=1 steps=200 save_every=100
```

| knob | mặc định | 2.1 tương đương | ghi chú |
|---|---|---|---|
| `n_layer` `n_embd` `vocab_size` `ctx_len` `chunk_len` `ffn_ratio` `head_size` | 12 / 768 / 65536 / 512 / 16 / 4 / 64 | same | `head_size=64` **bắt buộc** `chunk_len=16` (kernel là template) |
| `bitnet` | 1 | `bitnet=True` | ternary 6 ma trận backbone/block; `0` = dense linear |
| `grad_ckpt` | 0 | `grad_cp` | checkpoint theo block, xem số dưới |
| `ckpt_offload` | **0** | — | P1 (PLAN 12.2): boundary `ck_b` của **cả L layer** lên **một slab pinned host**, save **thẳng** từ forward (một bản fp32/rank, không buffer đôi, không round-trip device↔host), load vào đầu replay. Giá đo 04/11 ở `L=16/C768/T10240`: **2893,8 → 3210,5 ms/bước = +10,9 %** cho 1006 MB/step ⇒ **3,18 GB/s**, đúng trần PCIe; chi phí scale theo **1/C** (bytes ∝ `L·C·T`, thời gian ∝ `L·C²·T`) nên ở C4736 là **+1,8 %** — vì thế **tắt mặc định**, bật theo shape. `plan=1` in số host nó ăn: `pinned = L*B*T*C*4 = **8,67 GiB/rank**` cho shape deploy, chưa đo trên Kaggle (**G0 mở**). Gate `tests/ckpt_offload.py` (vector/parity/drop), và `plan_peak.py [anchor]` chốt `resident=1` = **4,25 GiB** ở L16 |
| `int8_master` | 0 | — | P3 item 1: master ternary lưu **codes int8 + per-row `scale = absmax/127`** (không phải `mean abs` — scale mean không có bất động điểm, `lr=0` cũng làm weights dịch). Chỉ áp cho **đúng tập `muon_takes`**, không có con đường "tất cả weights". Không đổi shape của GEMM. Gate `tests/int8_master.py`; **`+world>1` bị `exit(2)`** vì trao đổi weight của DP chép `t->d` fp32 |
| `int8_sr` | **1** | — | P3 item 2a: dither (error-diffusion) **cố định theo vị trí** (`splitmix64(index)`, không RNG, không phụ thuộc step/resume) cộng vào `w/scale` trước `nearbyintf`, margin `|d| <= 0,5·(1-2^-12)`. Mặc định BẬT vì tắt thì **12/16 ma trận đứng yên hoàn toàn**: update fp32 bị *khai tử* chứ không phải tích luỹ, nhân `lr_init` ×10 và bước ×80 vẫn không đi quá 3/16. Số đo: `gradcheck [tern8-drift]` (update 0,2 code) — round-to-nearest đưa **0,0 %** vào codes (0 phần tử dịch), dither **99,9 %** (3.249/16.254 = đúng 20,0 % như lý thuyết, mean 0,1983 code vs 0,1984 mong đợi), **scale không dịch một bit**; `int8_master.py [shadow]` **12/24 → 24/24** |
| `grad_stream` `gs_rows` | 0 · 512 | — | P3 item 2b-i: tích luỹ grad **theo lát row** để fp32 grad full-size không tồn tại. `gs_rows` **không phải** đơn vị giao thức và **không** là knob hiệu năng: gate đo `512` (**một lát**, `>= Cout`, số học bit-identical theo construction) vs `64` (**sáu lát**, nơi cublas có thể re-associate) và **`buf` không đổi**; 512 chỉ là giá trị mặc định chọn sẵn trong `model.h`. **Bốn cánh `exit(2)` reachable**: `+opt=muon` (NS cần cả ma trận), `+opt=adafactor` (`nu_c` là tổng theo HÀNG), `+accum>1`, `+grad_clip>0` — tức **2b-ii**, xem PLAN 12.6 5f. Gate `tests/int8_master.py [stream]` |
| `opt=adafactor` (+ `adaf_beta2` `adaf_eps2` `adaf_clip`) | `adamw` · 0.8 · 1e-3 · 1.0 | — | P3 item 3 (07/11): state = **momentum bậc hai factored `(rows+cols)·4` B**, chỉ factor khi **cả hai chiều ≥ 128** (`ADAF_MIN_FACTOR_DIM`, hằng số biên dịch — không phải knob runtime vì nó **đổi layout file `.afd`**); không có **first moment** — đó là lý do nó ở danh sách này. `nu_r` = trung bình hàng, `nu_c` = **tổng** cột, `rho_t = max(0.98, 1-t^-0.8)`, clip RMS lấy từ `g` **trước** `gscale`, `w -= lr·ic·u + lr·wd·w`. Ở 13B: **state 25,5 → 0,02 GiB/rank** (`plan=1`: 148,90 → 123,47). `adafactor=1` (không có `opt=`) chỉ **định giá** hai rung engine chưa chạy thật. Gate `tests/adafactor.py` 16 check + `gradcheck [adaf]` |
| `micro_bsz` | 12 | `micro_bsz` | sequence/micro-batch; token/mb = `micro_bsz*ctx_len` |
| `accum` | 1 | `accum_steps` | micro-batch mỗi step (global batch = token/mb × accum) |
| `ce_chunk` | 2048 | `ce_chunk` | chunk hàng của CE+L2Wrap; đòn bẩy VRAM rẻ nhất |
| `lr_init` `lr_final` `warmup_steps` `exit_tokens` | 6e-4 / 6e-5 / 267 / 0 | same | warmup tuyến tính theo **token** + cosine tới `exit_tokens`; `exit_tokens=0` ⇒ lr không giảm. **`warmup_steps` đếm bước GLOBAL**: `lr_at()` nhận `B*T*accum*world` — đúng lượng token mà `tokens_seen` thực tăng mỗi bước, khớp `tokens_per_step` của 2.1 (`sow_math_train_fp32.py:6115`). Trước bản vá call site truyền `B*T` (micro-batch) nên warmup bò xong **sớm gấp `accum*world` lần**: `267` thành bước 44 trên `world=2 accum=3`, và bước 89 trên run một card. `src/train.cu:732-767` in **một dòng `[lr]`** khai trước lịch *thực* của process: `cosine completes here` / `!! this process ends at N % of its cosine` (kèm con số `exit_tokens` nên truyền) / `prefix` (chạy dừng trong warmup — cột lr của nó không phải lr của lịch deployed) / `!! exit_tokens ... sits at or before the end of the warmup ... anneals nothing` (đích đặt *trước* khi ramp xong ⇒ prog kẹt ở 0, cosine không bao giờ bắt đầu). Không có bản nào *tự clamp* `exit_tokens`: một đích nằm ngoài process là hợp lệ đúng một trường hợp — một phiên của kế hoạch nhiều phiên, và chính trường hợp đó đã được dùng để nghiệm thu bản vá: `runs/kaggle-muon-anneal-t4.log` nối phiên cũ **3.297 bước** tới 144.961.536 token ⇒ **116/118 → 118/118**, và `runs/kaggle-percase-t4.log` (kernel chấm-only, leg 6 từ đó truyền `--out` và in `[percase]` vào log) **đo từng câu** cho hai câu lật lại đó |
| `beta1` `beta2` `adam_eps` `weight_decay` `grad_clip` | 0.9 / 0.99 / 1e-18 / 0.1 / 1.0 | same | gnorm toàn cục, clip trước; gnorm không hữu hạn ⇒ **bỏ step** |
| `opt` | `adamw` | `configure_optimizers` của `train_rwkv7.py` | `muon` = Newton-Schulz cho **ma trận 2-D có đuôi `.weight`**, loại `emb.`/`head.` (44 % tham số ở L12/D768); mọi tham số 1-D và mọi cặp LoRA ở lại AdamW. Chạy được cả `world=1` **lẫn** `world=2` |
| `muon_lr` `muon_momentum` `muon_momentum_warmup` `muon_nesterov` `muon_ns_steps` `muon_wd` | 30 / 0.95 / 500 / 1 / 5 / 0 | same | lr ma trận = lịch × `muon_lr`; momentum warmup 0.85→`muon_momentum`; `muon_ns_steps=0` tắt hẳn NS (chỉ dùng để đo *giá* của thuật toán); `muon_wd=0` vì reference của Muon không có weight decay |
| `muoncheck` | 0 | — | `N` = dump `muon{,_r<rank>}_{g,b,w}.bin` + `_idx.txt` (grad · buffer **trước bước** · weight **sau bước**) ở bước `N` rồi dừng; `2` = thêm phổ giá trị kỳ dị. Đây là cơ chế proof của `muon_check.py`/`muon_dp.py`, không phải thứ để bật khi train |
| `data` | `""` (synthetic) | `data_path` | `.bin` uint16 LE, cùng corpus `ADD_base_8M` |
| `vocab_map` | `none` | `vocab_map.npz` + mode `compact` | `none` = id **nguyên ven** như trong file, `V` do mình cầm; `auto` = `vocab_map.npz` nằm **ngay cạnh** `data` — tìm đúng một chỗ, không thấy thì in ra chỗ đã nhìn rồi chạy tiếp không-map; `<path>` = file đó, và đọc không được là **rc=2** chứ không âm thầm fallback. Map **đặt `vocab_size`** (`compact` 65536 → 221, `prefix` → `old_max+1`) và renumber ở **một chỗ duy nhất** — `Dataset::sample()`, đúng chỗ 2.1 làm trong `Sampler._load` — nên `x` và `y` đi qua cùng một bảng `fwd[65536]`, id lạ rơi vào `unk`. `corpus_tokens` của map phải bằng số token của file (sai ⇒ **FATAL**, vì map build từ corpus khác đánh số lại nhầm id mà loss curve không tự kể được); một `vocab_size=` cầm tay mà map contradict ⇒ **rc=2** chứ không bị ghi đè im lặng. Identity của map (`mode` `sha1` `vocab_size` `distinct` `old_max` `corpus_tokens` `vocab_sha1`) ghi vào `<ckpt>.vmap` cạnh mỗi checkpoint, và resume đối chiếu **bốn** trạng thái — map khác sha1, có map mà ckpt không record, có record mà không bật map ⇒ **rc=2 trước khi fork**. Reader là ZIP + DEFLATE + `.npy` + CRC-32 + SHA-1 viết tay trong `src/vocab.cu` (541 dòng): không link `zlib` vì cùng lý do `-lcuda` từng làm fail link trên image Kaggle. Số: `V=221` ⇒ **90.760.704 param**, `fp32 static` **3,06 → 1,35 GB**; nghiệm thu bằng cổng 13, bối cảnh ở §D |
| `data_warm` | 0 | — | `0` = đọc thẳng qua mapping (mỗi window = page fault), `1` = đọc tuần tự **một lượt** toàn file trước khi train (`madvise(WILLNEED)`, không tốn RAM thêm), `2` = chép corpus vào RAM và bỏ mapping (291 MB/rank cho `ADD_base_8M`). Không đổi **số học** của step — cùng seed, cùng offset; `in.txt` in `[data] warm=N over … MB trong … s`. Lý do nó tồn tại: mount `/kaggle/input` chỉ trả **1,9 MB/s** cho random read, nên `data` ăn **468 ms của một bước 1.760 ms** (`runs/kaggle-phases-t4x2.log`) và `warm=1` mua lại **+40 % kt/s** (2,99 → ~4,2, `runs/kaggle-datawarm-t4.log`). **`1` là default của harness Kaggle**, engine vẫn `0` vì ext4 cục bộ không phải trả cái giá đó |
| `pin_h2d` | 1 | — | `1` = ids và CE target đi lên card qua một **ring staging pinned 8 slot** (`stage_upload()`: `cudaHostAlloc` + `cudaMemcpyAsync` + một `cudaEvent` mỗi slot, slot chỉ bị ghi đè sau khi event của chính nó xong), `0` = quay lại đúng `cudaMemcpy` pageable chặn cả stream mà nó thay. `0` tồn tại để **đo**, không phải để dùng: hai đường chạy trong cùng một session, trên cùng cặp card, cùng seed. `cudaHostAlloc` thất bại thì tự fallback về đường chặn. Không đổi số học (`tests/phases.py` `[h2d]` chốt bằng `dpcheck`). Xem mục C của §Tracking |
| `resume` | `none` | `resume` | weights (`SOWC`) + AdamW `m,v,t` (section trong ckpt ở `world=1`, side-car `.r<rank>.swod` ở `world=2`) + buffer Muon `.mub`/`.mub.r<rank>` + **vị trí dữ liệu** (tính lại bằng `Dataset::advance()`, không lưu ở đâu cả) |
| `steps` `save_every` `log_every` `seed` `out_dir` | 0 (⇒100, smoke 30) / 0 / 1 / 42 / `./out` | same | `steps=0` + `exit_tokens` không tự giới hạn — tự tính |
| `plan` `smoke` `bench` `bench_warm` `diag` `dump` | 0 | — | `bench=1 steps=<N> bench_warm=<W>`: bỏ W step, đo N−W step |
| `phases` | 0 | — | `1` = bảng phân tách thời gian của MỘT bước (`[phase]`, xem mục DP): mỗi pha in `host/gpu` ms, cộng theo cửa sổ `log_every`, cả hai rank. **Đắt** — chèn một `cudaDeviceSynchronize` mỗi step (đo trên 3060: +0,3 ms/step ≈ 0,6 %, `tests/phases.py` giữ mức đó), nên bật khi chẩn đoán chứ không bật khi train |
| `world` | 1 | `nproc` | `2` = data-parallel: process fork chính là rank 0, con là rank 1; rank i bindings vào device `i % ndev`. **Chỉ nhận 2** |
| `shm_mb` | 0 (⇒ cửa sổ 16 MB) | — | trần cho vùng `/dev/shm`; 0 = dùng mặc định định sẵn, **không** suy từ dung lượng còn trống (xem mục DP) |
| `zero_cut` | `""` (midpoint) | — | chọn **điểm cắt** của vector phẳng khi `world=2`: mặc định = giữa vector (cân bằng **byte**), `<k>` = cắt ở phần tử `k`, `ns` = cắt ở **ranh giới ma trận** sao cho chi phí Newton-Schulz (`min²·max`) chia đôi. Mọi giá trị đều đi qua `align_cut()` — không ma trận nào bị cắt đôi, và quy tắc đó là **đúng đắn** chứ không phải cân bằng. `ns` chỉ có nghĩa khi có tensor `whole` (tức `opt=muon`), không có thì engine **từ chối rc=2** (`zero_cut=ns has nothing to balance`) chứ không âm thầm trả về midpoint. Số đo trên 3060: midpoint để **72/72** ma trận cho rank 0 (`apply` 312 ms gpu vs 17 ms của rank 1), `ns` đưa về **36/72 = 50,0 %** chi phí nhưng hai nửa lệch **45,2 M vs 145,9 M** nên rank 0 đẩy **145.876.992** phần tử mỗi pha thay vì 95.542.272 (23 → 35 window step). Knob này sinh ra từ §B |
| `dpcheck` | 0 | — | `1` = hai rank dùng **cùng seed** (quỹ đạo world=1) và dump slice grad/weight của mình ra `dp_g_r*.bin` / `dp_w_r*.bin` để `scripts/dpcheck.py` đối chiếu |

**Đơn vị: `kt/s` = nghìn token/giây** (giống BENCH.md của 2.1). `train_log.csv` một file/run,
header đúng một dòng.

## Số đo (RTX 3060 12 GB, 1 card, CUDA 12.4, L=12 D=768 V=65536 = 191.08 M, seed 42)

`accum=1`, `ce_chunk=512`, token/mb = `micro_bsz × ctx_len`. `peak` = live cao nhất trong một step
(b gồm 2.85 GB state tĩnh), `vram` = `cudaMemGetInfo` tức đã gồm cache của allocator. **Cả bảng này ở
`V=65536`** (id nguyên ven); cùng shape chạy qua `vocab_map` ⇒ `V=221`, model **90,76 M**, nhanh hơn
**29–37 %** với gần một nửa VRAM — sáu nhánh đối chứng ở
[`runs/local-vocabmap-speed-3060.log`](runs/local-vocabmap-speed-3060.log) và §D.

| token/mb | shape | **ckpt=1** ms/step | kt/s | peak | vram | **ckpt=0** ms/step | kt/s | peak | vram |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 1×512 | 185.1 | 2.77 | 3.93 | 4.10 | 151.5 | 3.38 | 7.28 | 7.67 |
| 1024 | 1×1024 | 318.2 | 3.22 | 4.21 | 4.42 | 260.0 | 3.94 | 10.31 | 10.76 |
| 1024 | 2×512 | 295.8 | 3.46 | 4.21 | 4.42 | 241.7 | 4.24 | 10.31 | 10.76 |
| 2048 | 2×1024 | 532.9 | 3.84 | 4.77 | 5.07 | **OOM** | — | — | — |
| 2048 | 4×512 | 511.8 | 4.00 | 4.77 | 5.07 | | | | |
| 2048 | 1×2048 | 587.2 | 3.49 | 4.77 | 5.07 | | | | |
| 4096 | 2×2048 | 1013.6 | 4.04 | 5.89 | 6.70 | | | | |

Bảng trên được **chạy lại đúng 9 nhánh** trong [`runs/local-3060-grid-smoke.log`](runs/local-3060-grid-smoke.log)
(blob Kaggle, `sm=86`) và tái lập trong ~1%: 2.79/3.49/3.84/4.00/4.04 kt/s, peak **đúng từng chữ số**,
ckpt0 = 3.36/4.21/OOM. Log đó cũng là lần diễn tập kernel Kaggle trên máy này.

* `grad_ckpt=1` **mất ~22% kt/s, đổi lấy −46…−59% peak** (10.31 → 4.21 GB ở 1024 token). Ở 2048
  token thì ckpt=0 không còn vừa card 12 GB nữa — checkpointing là điều kiện tồn tại, không phải tùy chọn.
* Soi từng dòng với 2.1 fp32 trên **cùng card này** (BENCH §1): 2.1 không grad_cp đạt 4,03 kt/s
  ở 2.048 token với **508 ms/step, 8,23 GB** (bsz 8 = 4.096 token là OOM); 2.2 ckpt=1 cùng mức
  2.048 token là **3,84 kt/s / 533 ms / 4,77 GB peak** — chậm hơn ~5% nhưng **gần 2× ít VRAM**,
  và đó chính là khoản mà 2.1 phải trả bằng grad_cp (3,61 kt/s ở 6.144 token, 5,32 GB). Ở
  4.096 token 2.2 đạt **4,04 kt/s, 5,89 GB** — mức 2.1 chỉ tới được khi bật grad_cp và tụt xuống
  3,61–3,68 kt/s. Nói cách khác engine C++ không thắng PyTorch fp32 về đỉnh tốc độ; nó thắng ở
  chỗ **cùng tốc độ với một phần hai VRAM**, tức cùng một batch khả dụng trên T4 16 GB.

**`accum` gần như free** (2×1024, ckpt=1): accum 1/2/4 → **3.87 / 3.94 / 3.95 kt/s**, peak **không đổi
4.77 GB** (buffer chỉ 3353 → 6712 → 13424 alloc/step, cache hit 100%). Trên 2.1, accum là bậc
VRAM↔kt/s (−6…−9.5%/bậc); ở đây global batch phình theo `accum` mà không tốn VRAM, đó là cách
lấy batch lớn trên T4.

**`ce_chunk` là đòn VRAM rẻ nhất** (2×1024, ckpt=1): 2048 → 3.81 kt/s, 5.89 GB; 512 → 3.82, 4.77;
128 → 3.74, 4.49. Tức −1.4 GB peak với 2% tốc độ.

**Thang dung lượng** (1024 token/mb, ckpt=1, `ce_chunk=256`):

| model | params | ms/step | kt/s | peak | vram |
|---|---|---|---|---|---|
| L12 D768 | 191.08 M | 322.0 | 3.18 | 4.02 | 4.23 |
| L16 D1024 | 349.49 M | 571.7 | 1.79 | 6.77 | 6.92 |
| L20 D1280 | 584.42 M | 932.8 | 1.10 | 10.68 | 11.14 |
| L20 D1536 | 795.67 M | **OOM ngay lúc build** | | | |
| L24 D2048 | 1.53 B | 22.81 GB riêng state tĩnh (plan) | | | |

### Đã sửa gì để có những số đó (nsys, cùng shape, trước → sau)

1. **`k_wternary<<<1,256>>>`** — một block 256 thread lượng tử hoá cả ma trận 2.4 M phần tử:
   **42.7% thời gian GPU**. Thay bằng hai kernel (`k_wtern_sum` + `k_wtern_apply`), một float tổng
   riêng mỗi block, mọi block quy về *cùng thứ tự* nên `scale` giống nhau từng bit: còn **1.6%**.
2. **`k_gsq` `atomicAdd` cho từng phần tử** — 191 M atomic dồn về **một** địa chỉ: **31.5%**.
   Giờ quy về shared theo block + grid cap 1024, một atomic mỗi block: còn **1.1%**.
3. **Không có caching allocator** — hàng nghìn `cudaMalloc/cudaFree` đồng bộ hoá mỗi micro-batch:
   1415 → 1024 ms/step. Allocator giờ là **best-fit + split + coalesce** (mục dưới) → **318 ms/step**
   ở 1024 token.
4. **Harness bench sai** — bản cũ chỉ timing một step rồi chia cho số step yêu cầu, nên mọi con số
   kt/s trong session đều phồng 10–20×. Các bảng trên đo bằng harness đã sửa
   (`bench_warm` bước ngoài đồng hồ, cửa sổ đo `steps − bench_warm`).

Profile hiện tại: GEMM cuBLAS ~48%, recurrence WKV-7 ~18% (fwd 9.4% + bwd 8.2%, bản thân nó tuần tự),
AdamW 5.5% (bandwidth-bound, ~228 GB/s trên tổng 360), `k_axpy` tích luỹ gradient 4.1%. Không còn
kernel nào chiếm sóng.

## Bộ nhớ: 16 B/param + graph một micro-batch

State tĩnh fp32: master 4 + grad 4 + AdamW `m,v` 8 = **16 B/param**; `graph` in ra là live của arena
(gồm state tĩnh), `peak` là cao nhất trong một step.

Allocator cache theo kiểu PyTorch: mỗi `cudaMalloc` là một **extent** (32 MB cho request nhỏ/vừa,
bội số 2 MB cho request lớn), block bên trong cắt ở độ phân giải **512 B**, lấy block **vừa nhất**
(best-fit), chia đuôi thừa trả lại cache, và **quays (coalesce) với hai hàng xóm khi free**.
Hai ràng buộc đã phải học bằng ví:

* **Nhãn size 2 MB cố định** (bản đầu) phồng footprint **7.3 GB live → 11.5 GB reserved** vì phần lớn
  activation nằm ngay trên ranh giới class.
* **Block không được vắt qua hai extent**: `cudaMemcpy/cudaMemset` kiểm tra vùng ghi nằm trong *một*
  allocation, nên block lai cho `invalid argument` dù địa chỉ hợp lệ. Mỗi block do đó mang `home`
  là extent của nó và chỉ quays trong extent đó. Pointer chỉ được `cudaFree` khi quays dựng lại
  nguyên vẹn một extent (đường thoát OOM: evacuate rồi cấp lại đúng size cần).

Kết quả: `vram 5.07 GB` cho live-peak `4.77 GB` — reserved bám live, và **100% cache hit**
(`buf 3353 hit 3353`).

## Data-parallel 2 rank + ZeRO-1 — đã có, và số đo thật trên 2× T4

`world=2` là branch **không có NCCL và không giả định PCIe-P2P** (hai T4 trên Kaggle không có NVLink,
chưa từng kiểm tra P2P ở đó, và link NCCL vào sẽ thành một dependency không kiểm soát được). Hai
process trên **một host** chia nhau một vùng `/dev/shm` đã `cudaHostRegister` — tức staging pinned mà
DMA tới thẳng `cudaMemcpy` được:

* **Layout**: `ddp::attach()` nhận đúng vector leaf của model, đánh số flat theo thứ tự `mdl.params`
  và cắt làm hai nửa liên tục. Trên shape 191.08 M: rank 0 `[0, 95.542.272)`, rank 1
  `[95.542.272, 191.084.544)`; `399+4 pieces`/`4+399 pieces` — chỉ 4 tensor bắc qua ranh giới.
  Điểm cắt là *phần tử* còn Newton-Schulz thì cần *cả ma trận*, nên `ddp::align_cut()` dời đúng điểm
  cắt giữa hai rank sang ranh giới tensor gần nhất **không nằm trong** ma trận Muon nào (hoà thì
  nghiêng về rank dưới): số byte mỗi rank đổi đi mỗi step là không đổi, chỉ chỗ cắt dịch. Bound thật
  của cú dịch là nửa `numel` của ma trận mà nó rơi vào — ở D768 ma trận to nhất là `ffn.key/value`
  4·768·768 = 2,36 M phần tử, tức hai rank lệch nhau nhiều nhất ~1,2 % của nửa model. Với
  `opt=adamw` thì không có tensor nào phải nguyên vẹn, `whole` rỗng và điểm cắt đứng đúng giữa
  (cổng `[align/adamw]` đòi đúng điều đó, để các số Muon bên dưới không thể là regression ngầm của
  đường AdamW).
* **Mỗi step**: backward trên batch của rank mình → **reduce-scatter gradient** (mỗi rank đẩy nửa
  *của peer* lên host, nhận lại nửa *của mình* đã cộng trung bình, `g = (g + peer) / world`) →
  `share_norm()` để gnorm **toàn cục** trước clip → AdamW chỉ chạy trên shard của mình →
  **all-gather master weights** đã cập nhật. `accum` micro-batch gộp xong mới đổi một lần, nên
  chi phí exchange là **mỗi step**, không mỗi micro-batch.
* **Cửa sổ 16 MB × 2 slot** (vùng `/dev/shm` in ra `32.0 MB` trong log), không phải 730 MB: 191 M
  param đi qua cửa sổ đó trong **23 vòng**, mỗi vòng 2 barrier → ~93 barrier/step — **con số của build
  trước #17**; từ bản có `overlap=` thì cả hai mode đi qua counter cộng dồn, nên log 28/10 in
  `barrier … over 1 waits` cho cả `overlap=0` (xem §Khác). Kích thước này
  **cố ý không lấy từ dung lượng còn trống của `/dev/shm`**: hai rank độc lập tính ra cùng một kế
  hoạch; nếu suy từ `statvfs` thì rank 1 có thể chờ một size mà rank 0 không bao giờ tạo, hoặc map
  quá EOF và ăn SIGBUS. `shm_mb=` chỉ là override từ argv. Docker mặc định cắt `/dev/shm` ở 64 MB —
  vùng 32 MB vừa trong đó, và số vòng barrier thì không đổi.
* **ZeRO-1**: `AdamW::init()` shard `m,v` theo `ddp::owned_range()` (alloc đúng `it.len`, `len==0`
  thì không có state nhưng vẫn giữ item để `zero_grad()` phủ đủ param) → **8 B/param thành 4
  B/param/rank**, tổng 16 → **12 B/param/rank**, và đó chính là ô `~1,25 B` trong bảng trần bên dưới.
* **Checkpoint**: `SOWC` **không đổi từng byte** (dưới DP, `save_checkpoint` chỉ ghi weights) —
  `sowc2pt.py` và evaluator 2.1 vì thế không cần biết DP tồn tại. State AdamW đi sang side-car
  `SWOD` **riêng từng rank**: `ckpt_last.pt.r0.swod` + `.r1.swod`, mỗi file 764 MB trên shape thật.
  `load_shard` từ chối nếu `world`/`rank` lệch và `train.cu` chết nếu `shard_step != step` của ckpt —
  resume sai rank là hỏng cả quỹ đạo, không phải thứ để im lặng bỏ qua. **Round-trip đã verify trên
  shape thật** (`world=2`, resume từ `ckpt_last.pt` step 20): rank 0 báo `optimizer shard 399/399
  slices … adam_step=20`, rank 1 `4/4`, step counter tiếp tục đúng và loss không nhảy. `opt=muon`
  thêm một side-car nữa, cùng luật "theo cặp cùng rank": `ckpt_last.pt.mub.r{0,1}` (mục Muon).

### Số đo

Log: [`runs/kaggle-dp1-t4x2.log`](runs/kaggle-dp1-t4x2.log) (2× T4, mỗi rank một card, 200 bước) và
[`runs/local-dp-3060.log`](runs/local-dp-3060.log) (diễn tập đúng kernel đó, **hai rank chung một
3060** — số kt/s ở cột này vì thế không so sánh được, chỉ có `xchg` và các cổng là có nghĩa).
Shape `L12 D768 V65536`, `micro_bsz=4 ctx_len=512 grad_ckpt=1` → 2.048 token/mb/rank, **4.096
token/bước toàn cục**.

| | 2× T4 (mỗi rank một card) | 3060 (2 rank / 1 card) |
|---|---|---|
| staging pinned | 32,0 MB · cửa sổ 4.194.304 phần tử × 23 vòng | giống hệt |
| Adam state mỗi card | **0,71 GB** thay vì 1,42 GB | 0,71 GB |
| graph peak / vram mỗi rank | **4,06 / 4,35 GB** | 4,06 / 8,72 GB |
| `xchg` mỗi step | **239 ms trung vị** (336 trung bình, 216 thấp nhất, 817 đỉnh) — **chỉ `reduce_grads()`**; `gather_weights()` đổi cùng số byte và không có cột nào (mục dưới) | 699–701 ms |
| kt/s **tổng hai rank** | **2,09** (1,75–2,50) | 1,98 |
| 200 bước · token | 819.200 token trong 396 s · loss 3,6876 → **1,2906** | 81.920 token · loss → 4,1166 |
| cổng `dpcheck` | grads max\|Δ\| **2,384e-07** = đúng floor nhiễu · weights **1,364e-12** → **xanh** | 1,788e-07 (floor 2,384e-07) → **xanh** |

**Câu kết của đoạn này đã phải viết lại, và nó là bài học của cái sàn sai.** Bản cũ đọc: "hai card
**không** nhanh gấp đôi một card — một rank đạt **2,23 kt/s · 917 ms/bước**, hai rank **2,09 kt/s**".
Hai vế đó không cùng shape: một rank được đo ở `accum=1` (2.048 token/rank·bước, cái *best rate* của
nó), còn cặp rank được đo ở một shape khác và quy ra kt/s trên **tổng** token. Run
[`runs/kaggle-overlap-t4.log`](runs/kaggle-overlap-t4.log) chạy `w1` — MỘT rank, **cùng đúng shape
per-rank** với nhánh `world=2`, cùng knob — và đáp số lật: **2.963,2 ms/bước · 2,07 kt/s cho một rank,
3,84 kt/s cho hai rank = 1,85×** (93 % của 2×), kể cả khi so với *best rate* 2,23 của một card thì cặp
card vẫn gấp **1,72×**. Cái còn lại của câu cũ là đúng: mỗi rank bị chậm hơn ~1 s so với lúc nó chạy
một mình, và phần đổi được (exchange) chỉ là một nửa khoản đó — đó chính là 0,85 s mà §C dưới quy kết
xong bằng `data` + nửa thứ hai của exchange.

Ba thí nghiệm mà bản cũ xếp hạng "đáng thử tiếp", tính tới hôm nay: **overlap exchange với backward theo
bucket** đã dựng xong và đã đo trên đúng cặp T4 — **+1,9 %** (3,77 → 3,84 kt/s), vì `STAGE_ELEMS` (32 MB
ngân sách staging) bị chia tiếp cho `ring` nên thêm ring chỉ thu nhỏ window chứ không thêm byte đang bay;
**barrier ngủ thay vì spin** là thứ đã có từ trước (`sched_yield` sau 1 K vòng, `usleep(20)` sau 8 K), và
`overlap=1` còn thay các barrier theo window bằng counter cộng dồn; dù sao cả bốn nhánh T4 đều đo
`barrier` đúng **0,0–3,6 ms/bước** — lí do thật là `accum=3` cộng exchange tự chặn stream, xem mục
*Exchange overlap* — nên không còn gì để tiết kiệm ở đó; **cửa sổ to hơn** bằng `shm_mb=512` **không có
tác dụng** vì knob đó chỉ nuôi nhánh mặc định. Ba nghi phạm của khoản 0,85 s thời viết đoạn này còn là ẩn
số (host memcpy chiếm CPU của rank kia, ~93 spin barrier, hai rank lệch việc) — cả ba nay có tên và có số
trong §C, và không cái nào là khoản to nhất. Cái còn lại vì thế không phải code mà là một nhánh đo:
**`win_mb=` × `ring=`** (736 MB pinned ⇒ 23/23 window rời sớm trên máy dev, chưa có số T4). Cái được ngay
từ đầu vẫn là bộ nhớ: **−0,71 GB mỗi card** (5,69 → 4,35 GB vram ở cùng 2.048 token/mb) và **gấp đôi
global batch với đúng một nửa state** — tức trần 0,94 B/rank nâng thành 1,25 B, và `plan=1` in con số đó
ra như một `[built]`.

### Bảng phân tách một bước (`phases=1`) — và `xchg` chưa bao giờ tính nửa thứ hai

Nghiêm túc đọc mục trên thì có một chỗ đáng ngờ: "0,85 s chưa được quy kết" chỉ là **hiệu số của hai
run**. `phases=1` đổi thành **phân tách của một run**: mỗi pha của step in `host/gpu` ms, cộng theo
cửa sổ `log_every`, **riêng cho từng rank**. Log: [`runs/local-phases-3060.log`](runs/local-phases-3060.log)
(3060, hai rank chung một card — cấu trúc bảng dùng được, absolute ms thì không).

```
[phase] 15 steps  host/gpu ms per step |  zg 0.7/5.9  data 5.3/2.3  fwd 255.6/253.3
                    bwd 577.0/773.2  reduce 690.8/494.7  norm 3.9/3.8  apply 0.7/18.2
                    gather 502.3/484.7  sync 0.0/0.0
[phase]   2036.3 of 2036.3 ms/step accounted = 100%, 0.0 ms unaccounted per step
[phase]   barrier 111.1 ms/step over 93 waits = 5.5% of the step, 9.3% of the exchange+norm host time
```

**Ba điều bảng đó nói, xếp theo độ lớn:**

* **`gather_weights()` là nửa thứ hai của exchange, và trước giờ nó không có số nào.** `reduce_grads()`
  được đồng hồ hoá, `gather_weights()` thì không — trong khi hai pha đổi **cùng một số byte**, chiều này đẩy
  grad xuống host để reduce, chiều kia đẩy weight đã cập nhật lên host để hai rank cầm lại bản như nhau. Trên 3060: `693+501 ms`, tức cái
  cột `xchg 239 ms` của run T4 chỉ là **58 %** của exchange thật, và "~0,85 s chưa giải thích được"
  nhiều khả năng te lại thành **~0,37 s**. Từ bản này log in `xchg <reduce>+<gather> ms`. Con số ngoại
  suy đó đã được đo thật ở mục dưới — trên T4 hai pha là `435+133 ms`, nên `xchg 239` là **64 %**.
* **`bwd host 577 < gpu 773` — tiền của backward trả ở bước *sau*.** Điểm chặn duy nhất của host trong
  pha forward là `cudaMemcpy(&lv, loss->d, …)`, nên phần GPU còn việc của bước N trả nợ vào host-time của
  `fwd` bước N+1 (và `sync` = 0,0 ms ở world=2 trong khi world=1 là 16,3: exchange tự chặn stream,
  không còn tail để chờ). Quy tắc đọc: **cột host = nơi process đứng chờ, cột gpu = stream làm gì**;
  host < gpu nghĩa là pha đó chưa trả xong tiền, host > gpu nghĩa là nó chờ (barrier, memcpy).
* **`barrier` không phải thủ phạm ở shape nhỏ**: 111 ms/step trên 93 lần chờ = **5,5 %** của step, dù
  hai process tranh nhau một card. Trên T4 nó **lệch theo rank** (164 ms ở rank 0, 47 ms ở rank 1) —
  mục dưới đo lại hẳn, và đó mới là điều barrier nói trên hai card thật.

Còn một kế hoạch trong mục cũ **hư không**: `shm_mb=512` không cắt bớt barrier — `plan_window()` bị
`SCRATCH_ELEMS` (16 MB device scratch, `cudaMalloc` cố định) kẹp, nên chạy `shm_mb=512` vẫn in
`32.0 MB … 4194304-element window x 23 iters`, y hệt mặc định. Muốn một vòng thay 23 vòng thì phải nâng
cả scratch (16 → 64 MB VRAM/rank, rẻ trên 16 GB), không phải chỉ region. Ghi lại để không ai mất một
run T4 vì cái knob tưởng là đã có.

Giá của thiết bị đo: `2036 ms/step` với `phases=1` vs `2041 ms/step` với `phases=0` (cùng run, cùng
seed) — cái giá phải trả là **một `cudaDeviceSynchronize` mỗi step**, và `tests/phases.py` giữ nó dưới
5 %. Ba bất biến của bảng cũng nằm trong cổng đó: **phủ ≥ 90 % ms/bước trên CẢ HAI rank**, **hai rank
chạy đúng cùng số barrier mỗi step** (lệch là deadlock 300 s, không phải chi phí), và world=1 không
được có thời gian trong `reduce`/`gather`.

### Cùng bảng đó trên 2× T4 — và pha to nhất của một bước không phải exchange

Log nguyên văn: [`runs/kaggle-phases-t4x2.log`](runs/kaggle-phases-t4x2.log). Đúng shape của run `dp1`
(L12 D768, `micro_bsz=4 ctx_len=512 accum=1 grad_ckpt=1` = 2.048 token/rank·bước, `opt=adamw`, corpus
`math_add8m.bin` **291 MB / 145,5 M token** trên `/kaggle/input`), 200 bước, **40 bảng — mỗi rank một
dòng**. Trung bình trên 20 cửa sổ 10 bước, host/gpu ms mỗi bước:

```
rank 0   zg 1/4  data 468/465  fwd 205/205  bwd 510/662  reduce 435/283  norm 3/3  apply 1/12  gather 133/123
                 step 1761,6 ms  |  barrier 164,3 ms / 93 lần chờ
rank 1   zg 1/4  data 493/490  fwd 234/234  bwd 569/731  reduce 321/159  norm 3/3  apply 0/11  gather 134/124
                 step 1752,0 ms  |  barrier  47,0 ms / 93 lần chờ
```

`barrier` nằm **trong** `reduce`+`norm`+`gather` (nó là thời gian chờ của hai pha đổi), không cộng thêm.
Cái bảng đó nói bốn điều:

* **`data` là pha to nhất: 468–493 ms = 27 % của một bước 1.760 ms — và card không làm gì trong lúc đó.**
  `host 468,4 / gpu 465,4` lệch nhau 3 ms. Đây là **chữ ký của một stream rỗng**: `data` chỉ enqueue đúng
  một kernel gather embedding, và kernel đó được launch *sau* khi host đã đứng lại, nên hai event hai bên
  khoảng đó cách nhau đúng bằng thời gian host đứng — **~0,47 s card ngồi không mỗi bước**. Mà nó **te dần
  theo run**: cửa sổ 1 → 20 là `773 → 245` (rank 0) và `791 → 280` (rank 1), dáng của page cache lạnh chứ
  không phải của một chi phí cố định. Việc `data` to đến thế là vì `sample()` lấy **B=4 cửa sổ 512 token ở
  4 offset ngẫu nhiên** = ~4 trang 4 KB mỗi bước, và mount `/kaggle/input` trả mỗi random read một cái giá
  rất khác giá của RAM: 468 ms / 4 fault ≈ **~120 ms cho một trang 4 KB**. Knob `data_warm=1|2`
  (prefault một lượt theo dãy / chép hẳn 291 MB vào RAM rồi bỏ mapping) đã được đo trên đúng cặp card
  đó — `runs/kaggle-datawarm-t4.log`: **2,99 → ~4,2 kt/s (+40 %)**, đổi bằng một lần 139 s đọc tuần tự
  vì mount chỉ trả **1,9 MB/s**, và không đổi số học của step. Khoản `~320 ms` còn lại trong `data` ở
  run đó KHÔNG phải file: đó là `embed` upload ids bằng `cudaMemcpy` HostToDevice từ pageable memory,
  một memcpy **chặn cả stream** — nó chỉ trở về khi DMA đã chạy, và DMA đó xếp hàng sau mọi thứ phía
  trước nó, tức sau backward của micro-batch trước (`runs/kaggle-datawarm-t4.log`: `data 285,7 / gpu
  0,1`). Lúc viết §C thì cột gpu đó còn đọc "286 ms của bước mà card không nhận một kernel nào" ⇒ giả
  thuyết: xoá memcpy là lấy lại 0,47 s card ngồi không. **Cả hiện tượng lẫn giả thuyết sai vì cùng một
  lý do: cột gpu ấy là của binary trước `[slots]`** — một event pair cho mỗi *tên pha* nên ở `accum=3`
  chỉ cửa sổ micro-batch cuối sống; nhân ba theo accum trên đúng các cửa sổ đó thì `probe_pf` đọc
  **100,08 %** và `probe_syn` **100,06 %** GPU trên bước. Card không ngồi không: nó đang làm việc mà
  cái memcpy bắt host đứng chờ, và đó là lý do `warm=1` mua được +40 % (bỏ page fault) còn bỏ memcpy
  thì không.
  `pin_h2d=1` đã dựng xong đường thay (ring 8 slot pinned + `cudaMemcpyAsync` + một `cudaEvent` mỗi slot;
  `tests/phases.py` `[h2d]` chốt bằng `dpcheck` rằng nó không đổi một bit nào của quỹ đạo), và phép
  A/B đã chạy trên **cả hai máy**. Máy này (`runs/local-h2dpin-3060.log`): `data` host **429,2 → 0,9
  ms** và đúng số đó dồn sang cột `fwd` host (`830,2 → 1258,3`) trong khi `fwd` gpu đứng yên (`823,8 →
  824,5`), hiệu số nằm trong sàn run-to-run của chính phép so (**+8,6 / +7,8 ms** ở `world=1`, **+23,8
  rồi −16,8** ở `world=2`). Đúng cặp T4 (`runs/kaggle-h2dpin-t4.log`, leg 5f, hai nhánh cùng session
  cùng lệnh chỉ khác `pin_h2d`, 40 bước): `data` **320,7/0,2 → 0,4/0,1**, `fwd` host **634,9 → 955,2**
  với `fwd` gpu **634,8 → 634,0**, trung bình bốn cửa sổ **2850,7 → 2869,8 ms = +0,7 %**, recap
  **4,33 → 4,20 kt/s**. **Không máy nào trong hai máy có chỗ để `pin_h2d` mua tốc độ** — cái chờ đổi
  *cột*, không đổi *bước*, vì hàng đợi vẫn phải cạn trước lần readback loss 4 byte cuối `fwd` dù copy
  đi bằng đường nào. Knob giữ `1`; việc còn lại nếu còn đuổi cái chờ đó là **bỏ lần readback loss mỗi
  step** (đọc `lv` về host ngay tại chỗ), không phải cái copy — chưa làm, vì nó đổi cả dòng `[step]`
  lẫn nhịp log và chưa có gì buộc phải đổi.
* **`gather` = 133 ms — nửa thứ hai của exchange, và trước run này nó chưa từng có số.** `133,4–136,4`
  trên 40 cửa sổ (lệch 2 %), gpu `123` — một đường memcpy thuần, và **không đổi theo rank**, đúng như hai
  pha mà mỗi rank đẩy cùng một lượng byte: shard nó sở hữu là 95.542.272 param × 4 B = **382 MB**, đi
  trong 133 ms tức **~2,9 GB/s**. Mỗi pha là 23 vòng của một cửa sổ 4.194.304 phần tử (16,8 MB) —
  23 × 16,8 = đúng cái shard 382 MB — đi qua `/dev/shm` với hai process cùng đẩy, nên con số đó là trần
  copy của chính hộp này chứ không của engine. So với 3060 (`gather 502 ms`, hai rank chung một card) thì
  số T4 mới là số của phần cứng.
  Chiếu vào cột cũ: `xchg 239 ms` của `dp1` **chỉ là 64 %** của exchange; exchange thật trên T4 là
  `435 + 133 = 568 ms` host mỗi rank mỗi bước.
* **`barrier` lệch rank 3,5×, và cái lệch đó nói ai chậm.** Rank 0 chờ **164 ms** (77–298), rank 1 chờ
  **47 ms** (14–88) — rank 0 đến trước nên đứng nhìn. Nhìn sang hai cột kia thì thấy vì sao: rank 1 làm
  `fwd 234` vs `205` và `bwd host 569 / gpu 731` vs `510 / 662`, tức **cùng một lượng việc, card của rank 1
  chậm hơn ~12 %**. Trên hai T4 trong cùng một hộp cái đó là chuyện thường (khác cầu PCIe, khác tiến trình
  dùng chung 4 core), và nó đặt trần cho mọi tối ưu exchange: **164 ms barrier của rank 0 không phải chi
  phí của protocol, mà là giá của tấm card chậm hơn** — overlap không xoá được, chỉ đổi người chờ.
* **Bảng cộng lại vừa khít, nên "0,85 s chưa quy kết" không còn nữa.** `1756,5 of 1756,5 ms/step accounted
  = 100 %` trên cả hai rank, chỗ chưa quy kết là **0,1 ms**. Khoản mà cột `xchg` để lại trước đây giờ có
  tên: `data` 468 + `gather` 133, tức **hai pha mà cột đó chưa từng đo**, cộng lại ~0,6 s — đúng cái
  khoảng từng được gọi là "chưa giải thích".

Thứ tự việc vì thế đổi so với kế hoạch cũ: **`data` trước, exchange sau** — và nó đã chạy: A/B trên đúng
cặp card đó (`runs/kaggle-datawarm-t4.log`) cho **+40 % kt/s** vì một cái knob, không đổi thuật toán,
không đổi số học của step. Overlap bucket (mục #17 dưới Tracking) chỉ có thể giấu phần exchange *không
phải* barrier — `568 − 164 = ~404 ms` ở rank 0 và `458 − 47 = ~411 ms` ở rank 1 — vào `bwd`, và trần lợi
ích bị chính mức lệch card kẹp; `data` thì rẻ hơn thế và **đã** mua được. Hai con số của bảng trên (0,47 s
idle + 133 ms gather chưa từng đo) là lý do run `dp1` (2.008 ms/bước, 2 rank) chưa bao giờ vượt nổi 2× của
một rank (917 ms/bước) — khoản thứ nhất đã xoá bằng `data_warm=1`, khoản thứ hai vẫn còn nguyên và là việc
của Bước 3.

### Một rank chết lúc resume — và vì sao `nvidia-smi` chỉ hiện MỘT card đang chạy

Ba lời từ chối trong khối resume (`.swod` không dùng được, shard lệch step so với weights, chỉ có
**một nửa** cặp `.mub.rN`) là quyết định **theo từng rank**, vì file cũng theo từng rank. Rank từ chối thì
thoát; rank kia không biết gì — nó load xong, build, bước vào `reduce_grads()` và **quay hết
300 s barrier timeout** rồi `abort()`. Trong năm phút đó: đúng MỘT card hiện busy, log không một dòng
giải thích, và `timeout 300 ./build/sow_train` chỉ giết process mà nó khởi tạo — rank 1 ở lại, mồ côi,
giữ hơn 1 GB VRAM. Bốn nhánh này, log nguyên văn:
[`runs/local-dp-teardown-3060.log`](runs/local-dp-teardown-3060.log).

Sửa bằng cách trả lời thẳng "peer còn sống không" thay vì suy ra từ thời gian:

* `Ctrl` trên `/dev/shm` có thêm `pid[2]` và `alive[2]` (0 = chưa lên, 1 = đang chạy, 2 = đã chủ động
  rời); mỗi rank ghi ngay sau khi attach, `atexit` ghi 2, `detach()` cũng ghi.
* `barrier()` hỏi **mỗi lượt `sched_yield`**. `peer_gone()` hoặc thấy cờ 2, hoặc thấy pid đó không còn
  là task. Từng cái một mình đều không đủ: SIGKILL (kẻ ghi OOM của Kaggle) không chạy `atexit`, còn
  một rank chết TRƯỚC khi kịp ghi vào region thì không để lại cờ nào — nên pid của peer lấy từ `fork()`
  (rank 0) và `getppid()` (rank 1), không lấy từ region. Trạng thái đọc từ `/proc/<pid>/stat` chứ không
  phải `kill(p,0)`: rank 1 là **con** của rank 0 nên nó thành zombie, và zombie trả lời "còn sống".
  Ở chiều ngược lại, `fopen("/proc/<pid>/stat")` mà lỗi **không phải** ENOENT (không có `/proc`, EPERM)
  thì trả lời "còn sống" — một false positive ở đây giết cả run lành ngay step đầu tiên.
* Rank sống sót in `rank 1 is gone (it exited -- its own message above says why)` rồi `exit(2)`. Rank 0
  đợi rank 1 trên **mọi** đường thoát — hook đăng ký ngay cạnh `fork`, và đăng ký TRƯỚC hook của
  `attach()` vì `atexit` chạy ngược thứ tự: phải để lại lời chào đã, rồi mới đi đợi; ngược lại là hai
  rank đứng nhìn nhau đúng 300 s. Chờ đó **có trần 60 s rồi `SIGKILL`**, vì một đường nó không tự giải
  được: rank 0 mà chết ở `cudaHostRegister`/`ftruncate` thì chưa kịp ghi cờ nào, còn rank 1 thì đang
  đứng chờ cái cờ đó.
* Region `/dev/shm` cũng được giải phóng trên mọi đường thoát. Region to theo model (1,5 GB cho
  191 M param) mà `/dev/shm` của Kaggle chỉ vài GB: ba lần thử hỏng để lại ba region thì lần thứ tư
  chết vì `ftruncate`, một lý do không liên quan gì tới tham số của chính nó.
* Cùng họ lỗi, nhìn từ phía kia: `init_device(rank % ndev)` với `ndev == 1` đặt **cả hai rank lên
  device 0** trong khi log vẫn nói `world=2` — đó là dáng của một `CUDA_VISIBLE_DEVICES` rò rỉ từ
  kernel chấm điểm. Dòng `[dp]` giờ in thêm `[dp] !! both ranks share device 0 ...` và nói rõ do env
  mask hay máy chỉ có một card, vì `nvidia-smi` trông y hệt nhau ở hai trường hợp.

`tests/dp_teardown.py` (cổng 11, shape nhỏ, `world=2`) đo bốn nhánh: `.swod` của **rank 0** hỏng ⇒ cả
hai chết trong **0,57 s**, rc=2; của **rank 1** ⇒ **0,45 s**; `kill -9` rank 1 giữa chừng ⇒ rank 0 dừng
trong **0,26 s** (nhánh này cờ `alive` bất lực, chỉ `/proc` mới thấy); và một resume **lành** vẫn tới
step 12, `/dev/shm` sạch, `/proc` không còn `sow_train` nào. Các con số đó phải so với **300 s** của
code cũ, không phải với 0,45 s của nhánh lành.

### Exchange overlap — `overlap=1`: một window đi được khi block dưới nó còn đang tính

Bảng T4 ở mục trên kẹp trần của việc này trước khi nó được làm: `reduce`+`gather` = **568 ms host/rank/bước**,
trong đó **164 ms là barrier của rank 0** — chờ tấm card chậm hơn, overlap không xoá được. Phần còn lại
(~404 ms) là **chờ cái cổng mà protocol bắt hai bên mở từng cái một**: mỗi window của `overlap=0` vẫn
phải viết → publish → đọc → consume xong mới tới window kế. Trước #17 cái đó là **hai barrier mỗi window**
→ một bước 191 M trả **93 lần chờ**; từ #17 nó là một vòng counter cộng dồn (đếm vào `counter wait`,
không còn vào `barrier` — xem §Khác), và cái mà `overlap=1` bỏ là *tính tuần tự* của vòng đó, không phải
lệnh chờ. `overlap=1` bỏ đúng cái đó, và chỉ cái đó — số byte, bảng piece, cách cộng, tất cả giữ nguyên.

**Bốn thứ đổi, và mỗi thứ là một cách sai âm thầm** (`src/ddp.cu`, knob `overlap= ring= win_mb=`):

* **Ring + hai counter cộng dồn thay cho barrier theo window.** Mỗi rank có `ring` slot; phía gửi ghi
  `prod`, phía nhận đọc xong thì ghi `cons`, cả hai bằng `cudaEvent` (`ev_prod`/`ev_cons`) chứ không bằng
  host barrier. Một window được phép **đi trước khi** window cũ ở slot đó được đọc — off-by-one ở đây là
  gửi lẫn byte của người khác, nên `ring=1` (mặc định khi `overlap=0`) vẫn chạy qua đúng code này: nó
  chính là lockstep, chỉ khác ở chỗ không có điểm release.
* **`pend[]` (số piece còn nợ trong từng window) + `fin[]` (piece nào đã final) thay cho "mọi thứ dưới
  vạch này đã xong".** Không dùng tiền tố được vì `emb` nằm **giữa** hai dãy đã release — nó là một cái
  HOLE. Số thứ tự window đếm **từ trên xuống** (`win_span`) để khớp thứ tự backward hoàn thành; một cái
  index sai là ship một gradient vẫn đang được cộng tiếp.
* **`grads_ready()` chỉ bắn ở micro-batch CUỐI** (`accum>1`). Bắn sớm = ship một tổng chưa đủ, và đó là
  kiểu bug mà một đường loss 12 bước giấu 10 bước rồi mới nhận. Đầu mối release ở `model.cu:
  backward_ckpt(loss, release)` — head/`ln_out`, từng block theo chiều backward, rồi `emb`; thứ không
  được đặt tên nào gọi thì `reduce_grads()` tự release, nên bỏ sót một block chỉ mất overlap chứ không
  sai số.
* **Một luật giữ toàn bộ: một lời hứa đã ghi vào `prod`/`cons` mà chưa chắc là copy đã xong thì không
  được phép rời hàm** — `flush_announce()` đứng ở cuối `reduce_grads()` và `gather_weights()`.

Còn hai chỗ mà bản pipe không được phép bỏ: `ev_join` (MỘT event copy→compute mỗi chiều, để stream tính
chờ byte chứ không chờ host), và việc tạo grad cho **cả hai phía** trong `dir_begin()` — bản đầu chỉ tạo
cho phía gửi nên `window()` dereference `t->grad == NULL` ở phía nhận, segfault rc=139, hai rank im lặng.

**Bằng chứng máy-độc-lập là con số, không phải đồng hồ.** Trên máy dev chỉ có MỘT card mà hai rank
cùng đòi nó, nên "nhanh hơn" ở đây là thứ có thể lật theo nhiễu; cái nói lên chuyện là
`[early]`: **"E of T gradient window(s) per step left on a release point"** — in mỗi step khi
`phases=1`, E đếm bằng `sends_early()`/`sends_total()`. Shape L4/D256/V4096, `ctx=128 accum=2
win_mb=1` ⇒ **11 window mỗi pha**:

| nhánh | window rời sớm | `xchg` host (reduce+gather) | ms/bước (rank 0) | kt/s |
|---|---|---|---|---|
| `overlap=0` | **0/11** (không có dòng counter nào — đúng, hook không bật) | 44,3 + 42,4 ms | 74,6 | 13,75 |
| `overlap=1 ring=2` | 2–3/11 | 32,9 + 39,1 | 67,1 | 15,85 |
| `overlap=1 ring=4` | 4/11 | 34,8 + 35,2 | 66,3 | 15,16 |
| `overlap=1 ring=8` | 8/11 | 37,1 + 35,1 | 67,6 | 15,07 |
| `overlap=1 ring=12` | **11/11, mọi step** | 45,0 + 36,8 | 66,0 | 15,51 |

Đọc theo cột đầu: **ring chính là số window được phép đi sớm**, và ring = số window mỗi pha (12 ≥ 11) thì
toàn bộ exchange rời đi trong lúc backward. Rank 1 ở nhánh đó chỉ còn chờ **7,1 ms/step** thay vì 35,8.
Đọc theo cột thời gian thì **ring=8 và ring=12 không thắng ring=2** — mỗi vòng publish/consume là một lần
hai process tranh nhau 4 CPU, window nhỏ hơn nghĩa là nhiều vòng hơn; độ sâu nào đáng là câu hỏi của
**card thật**, không của tấm card bị hai rank xé đôi này. Log nguyên văn năm nhánh + gate:
[`runs/local-dp-overlap-3060.log`](runs/local-dp-overlap-3060.log).

**Bảng đó có một chỗ phải đọc nghiêng, và nó chỉ lộ ra trên T4.** Năm nhánh kia giữ `win_mb=1` nên
*kích thước window cố định* trong khi ring đổi — vì thế ring=12 mới đủ tay với 11 window. Ở mặc định
thì khác: `win_mb=0` nghĩa là **chia một ngân sách cố định cho ring**, nên đổi ring là đổi luôn cửa
sổ, mẫu số `window mỗi pha` lớn theo đúng tỉ lệ. Bảng dưới là số của cách đó.

**Nhánh `w1` đã chạy lần đầu, và nó nói luôn vì sao số ở trên là *dưới* của những gì có thể đạt.** Cùng
shape per-rank (`micro_bsz=2 ctx_len=128 accum=2`, L4/D256/V4096) nhưng MỘT rank, không exchange:
**20,6 ms/bước · 24,90 kt/s**, `reduce`/`gather` đúng bằng **0,0 ms** (bất biến cổng `phases.py` giữ).
Bước `world=2` của **đúng lệnh đó** (`win_mb` mặc định nên chỉ 2 window mỗi pha) là **68,6 ms**, trong
đó host chờ exchange **46,0 ms** — mà `bwd` trên card chỉ **~19 ms gpu**. Nghĩa là ở shape này exchange
**to gấp 2,4 lần chỗ nó có thể trốn**, nên giấu được bao nhiêu là giấu
và con số 3–10 % ở bảng trên là trần của nó. Trên T4 tỉ lệ ngược hẳn: exchange `435 + 133 = 568 ms`
trong khi `bwd` là **662–731 ms gpu** — chỗ trốn *to hơn* chỗ cần trốn, nên kỳ vọng đặt ra là cùng đoạn
code đó sẽ mua được nhiều hơn nhiều trên cặp card thật. **Kỳ vọng đó sai, và log T4 nói vì sao.**

**Số đo T4 của bốn nhánh** (`runs/kaggle-overlap-t4.log`, 28/10; L12 D768 V65536, `mb=2 ctx=1024
accum=3` = 6.144 token/rank·bước, 40 bước mỗi nhánh, cửa sổ `[phase]` cuối = bước 31–40; host ms/bước):

| nhánh | window × ring (pinned) | window mỗi pha | rời sớm r0 / r1 | r0 `reduce`+`gather` | `counter wait` r0 / r1 | ms/bước | kt/s |
|---|---|---|---|---|---|---|---|
| `x0` `overlap=0` | 16 MB × 1 (32 MB) | 23 | — | **437,8** | — | 3345,1 | 3,77 |
| `w1` một rank | không exchange | — | — | **0,1** | — | 2963,2 | **2,07** |
| `x2` `ring=2` | 8 MB × 2 (32 MB) | 46 | 4/46 · 2/46 | 389,2 | 380,0 / 712,4 | 3176,9 | 3,84 |
| `x8` `ring=8` | 2 MB × 8 (32 MB) | 183 | 16/183 · 8/183 | 379,2 | 365,2 / 586,1 | 3181,9 | 3,84 |

**Bốn nhánh đó chạy trên synthetic** (leg 5c chưa truyền `data=`). Lần đo thứ hai trên 2× T4
(`runs/kaggle-dpres-t4.log`, 28/10, **cặp card thứ tư**, corpus 277,5 MB gắn vào, thêm nhánh
ngân sách `23@16`; cùng shape, 40 bước/nhánh, cửa sổ `[phase]` cuối = bước 31–40, host ms/bước):

| nhánh | window × ring (pinned) | window mỗi pha | rời sớm r0 / r1 | r0 `reduce`+`gather` | `counter wait` r0 / r1 | ms/bước | kt/s |
|---|---|---|---|---|---|---|---|
| `x0` `overlap=0` | 16 MB × 1 (32 MB) | 23 | — | **423,4** | — | 3035,1 | 4,01 |
| `w1` một rank | không exchange | — | — | **0,1** | — | 2790,8 | **2,18** |
| `x2` `ring=2` | 8 MB × 2 (32 MB) | 46 | 4/46 · 2/46 | 396,6 | 389,4 / 625,9 | 3001,9 | 4,07 |
| `x8` `ring=8` | 2 MB × 8 (32 MB) | 183 | 11/183 · 8/183 | 359,7 | 345,6 / 505,6 | 2947,3 | **4,18** |
| `x23w16` `ring=23 win_mb=16` | **16 MB × 23 (736 MB)** | 23 | **23/23 · 23/23** | 356,5 | **128,3 / 368,3** | 2966,8 | 4,15 |

* Nhánh ngân sách **làm đúng điều mô hình nói trên card thật**: mọi window rời sớm trên release point
  ở **cả hai** rank, và `counter wait` của rank 0 rơi **345,6 → 128,3 ms** (÷ 2,7). Nó **không** mua
  thêm tốc độ so với `ring=8` — 4,15 vs 4,18, trong biên nhiễu của một nhánh 40 bước — vì cái chờ nó
  gỡ khỏi rank 0 chính là cái rank 1 đang cầm (**368,3 ms**). "Overlap đổi người chờ, không đổi tổng
  thời gian chờ" tái hiện ở đầu *23/23*, không chỉ ở đầu 1/23. **Đây là lý do mặc định lật sang
  `overlap=auto` + `ring=8`** (bảng ở §Tracking), chứ không phải sang nhánh 736 MB.
* `w1` **2,18 kt/s** cạnh `x0` **4,01** = **1,84×** — lặp lại 1,85× của bảng trên, trên cặp card khác
  và với corpus thật. Toàn bộ cặp số này là lý do `--set ovl=1` không còn là "một nhánh để thử".

* **`w1` = 2.963,2 ms/bước · 2,07 kt/s** là con số nghiệm thu của Tracking C thiếu từ đầu: hai rank
  cùng batch/rank đạt **3,84 kt/s = 1,85×** một rank (**93 %** của mức lý tưởng 2×), với cái giá phối
  hợp **213,7 ms/bước = 6,7 %** bước. Một nửa cái lãi *không* đến từ compute: `fwd 724,5 / bwd 1.722,5`
  của `w1` gần bằng rank 0 của `x2` (`722,2 / 1.730,7`), nhưng `w1` phải tự trả `norm 165,2` host +
  `apply 1,2/22,5` + `sync 21,3` trong khi world=2 chỉ `2,8 / 1,2/11,7 / 0,0` — ZeRO-1 chia đôi phần
  post-step, đó mới là chỗ rank thứ hai sinh lời.
* **Overlap mua **+1,9 %** (3,77 → 3,84 kt/s) — exchange host của rank 0 giảm thật (437,8 → 389,2 →
  379,2 ms) nhưng không đủ, và thủ phạm là **ngân sách staging chứ không phải lịch copy**:
  `STAGE_ELEMS = 1<<23` floats (32 MB) chia đôi cho hai rank rồi **chia tiếp cho ring**, nên `ring=8`
  không thêm byte đang bay mà chỉ thu nhỏ window (2 MB × 183 window). Số window rời sớm xấp xỉ
  `ring`, số window mỗi pha xấp xỉ `ring × 23` ⇒ **tỉ lệ sớm ≈ 1/23, bất biến theo ring**. Đúng chỗ
  đó của suy luận đã được kiểm lại trên máy này với **chính 191 M params** (`ctx=128 mb=1 accum=1`):
  `ring=2` → 2/46, `ring=8` → 8/183, và **`ring=23 win_mb=16` (region 736 MB pinned) → 23 of 23** —
  mọi window của bước đi trên điểm release, `counter wait` rơi từ **918,8 / 912,1 ms**
  xuống **451,8 / 397,4 ms**
  (bốn nhánh nguyên văn ở cuối [`runs/local-dp-overlap-3060.log`](runs/local-dp-overlap-3060.log)).
  Knob phải đo tiếp trên T4 vì thế không phải `ring=` một mình mà là `win_mb=` × `ring=`
  (`ovl_ring` nhận cú pháp `ring@win_mb` từ 28/10, và `2,8,23@16` đã thành **mặc định của harness** —
  một lần `--set ovl=1` là đủ để đo cả ba).
* **`barrier` bốn nhánh chỉ 0,0–3,6 ms**, không phải 164 ms của log cũ, và **cả bốn đều in `over 1
  waits`**: counter cộng dồn đã thay vòng barrier theo window ở **cả hai mode**, nên khoản 93 lần chờ
  không còn tồn tại để mà đo; phần chờ thật chuyển sang cột `counter wait` (365–712 ms). Người chờ thì
  đổi theo cặp card — lần này **rank 1 là card nhanh hơn** (`fwd 656,9` vs
  `725,9`, `bwd gpu 2.076,8` vs `2.231,7`) và chính nó lãnh `counter wait` 586–712 ms. "overlap đổi
  người chờ, không đổi tổng thời gian chờ" tái hiện nguyên văn; cái không tái hiện là *ai* chờ.
* **Số học xanh trên hai card thật, cả hai mode** (leg 3c chạy mỗi mode hai lần để đo sàn của chính nó):
  `overlap=0` grads `max|d| = 2,384e-07` với sàn run-to-run `2,086e-07` (limit 4×), weights
  `1,364e-12` = đúng sàn; `overlap=1 win_mb=1 ring=4` grads `2,682e-07`, weights `1,364e-12`.
* **Thiếu của chính run đó**: leg 5c không truyền `data=` nên bốn nhánh chạy synthetic (`data` vẫn
  ~303–331 ms, đúng cỡ nhánh `syn`/`pf` của log datawarm, nên các cột exchange so được với nhau,
  nhưng loss ở đó không phải loss trên corpus). Đã vá `{darg}` vào leg 5c.

Vì sao early-count không tự động bằng thời gian: nhịp bơm của mỗi rank do **điểm release của chính rank
đó** quyết định, mà nửa mà rank 1 gửi (các block dưới) lại là nửa **final muộn nhất** — nên ring nông
kẹp cả hai chiều, và ring sâu chỉ mở được nút đó ở phía nhận.

**Số học không đổi** — cổng `tests/dp_overlap.py` (mục Test) chốt bằng bốn cách, trên shape 742.656 param
và trên đường loss 12 bước: `world=1` vs `world=2 overlap=1` lệch grads **1,192e-07 = đúng sàn nhiễu
run-to-run**; `overlap=0` vs `overlap=1` cùng seed lệch **8,941e-08** (sàn 1,490e-07) và weights
**5,960e-08 = đúng sàn**; đường loss pipeline-vs-lockstep xấu nhất **3,44e-03 = 1,7× sàn trong-chế-độ
2,04e-03** (deep-ring 2,8×, accum=3 **0,1×**, `grad_ckpt=0` **0,5×**). Hai deadlock đã tìm ra đều chết ở
cánh cổng `[live]` (mọi nhánh có hard timeout, xong không còn `sow_train` và không còn `/dev/shm/sow22-*`):
một là grad null trên đường nhận (hai rank im lặng), một là mỗi bên chờ một `prod` mà bên kia chỉ retire
sau cái barrier nó không bao giờ tới — sửa bằng cách dời `retire()` vào **chính vị từ chờ** rồi thêm
`flush_announce()`.

## Muon — `opt=muon`: thay AdamW bằng MomentUm Orthogonalized by Newton-Schulz


Nguồn thuật toán: [`BlinkDL/modded-nanogpt-rwkv`](https://github.com/BlinkDL/modded-nanogpt-rwkv)
(`train_rwkv7.py:182-280` là `zeropower_via_newtonschulz5` + `Muon.step`, `:655-677` là cách chia
optimizer, `:824` là warmup momentum). Cài đặt trong engine: `src/muon.cu` (kernel + 15 GEMM/matrix)
nối vào driver ở `src/train.cu:475-484` — `AdamW::step()` được **tách** thành `gsq()` + `apply()`
để một ngưỡng clip toàn cục phủ cả hai optimizer; chia clip một nửa model mà không nửa kia thì
phép so sánh AdamW/Muon không còn ý nghĩa.

**Cách chia (đúng như reference, không tự sáng tác):** Muon lấy **ma trận 2-D có đuôi `.weight`**,
loại `emb.` và `head.`; mọi tham số 1-D và mọi cặp LoRA (ở đây không mang đuôi `.weight`) ở lại
AdamW. Trên L12/D768 đó là **72 ma trận = 84.934.656 tham số = 44%** của model: 4 ternary backbone
`[C,C]` + `ffn.key [4C,C]` + `ffn.value [C,4C]` mỗi block. `emb`+`head` chiếm 53% nên phần còn lại
vẫn chạy AdamW với lr của lịch hiện tại.

**Một bước của Muon, per matrix** (tất cả trên một stream, không host-sync ở giữa):
`buf = m·buf + g·gscale` → `u = g·gscale + m·buf` (Nesterov) → `X = u/(‖u‖+1e-7)` với ‖u‖² tính
ngay trong kernel momentum → **transpose nếu rows>cols** để làm việc ở layout `[min,max]` → 5 lần
`X = 3.4445X − 4.7750·(XXᵀ)X + 2.0315·(XXᵀ)((XXᵀ)X)` → transpose về `[R,C]` → `p −= lr·√max(1,R/C)·X`.
Hai lần transpose tồn tại chỉ để mọi GEMM là row-major không cờ transpose và bước cập nhật cuối là
add phần tử liên tục; chi phí của nó nằm trong 293 ms dưới đây.

### Số đo thật trên 3060 — A/B cùng config, cùng seed, cùng corpus, cùng lịch lr

`n_layer=12 n_embd=768 vocab_size=65536 ctx_len=1024 micro_bsz=2 accum=3 grad_ckpt=1 seed=42
warmup_steps=267 exit_tokens=144953856 data=math_add8m.bin steps=300` (6144 token/bước), chỉ khác
nhau ở `opt=`:

| | AdamW | **Muon** (`muon_lr=30` ⇒ 1,8e-2 lúc lr_init) |
|---|---|---|
| loss bước 50 / 100 / 200 / 300 | 1.3748 / 1.3547 / 1.3039 / **1.2382** | 1.3886 / 1.3235 / 1.2275 / **1.1705** |
| loss tốt nhất trong run | 1.2288 | **1.1649** |
| kt/s trung bình (90% sau) | **3.776** | 3.226 |
| vram | **5.073 GB** | 4.762 GB |
| static state (graph) | 2.85 GB | 2.53 GB |

Bước Muon *vượt* AdamW ở khoảng bước 70; trước đó AdamW tốt hơn (bước 10: 3.6275 vs 3.9603) vì lr
Muon nhân 30 vẫn đang bò trong warmup. Quy đổi ra thời gian: AdamW tới mức loss tốt nhất của chính nó
(**1,2288**) ở **bước 286 = 7,7 phút**, Muon tới đúng mức đó ở **bước 165 = 1.013.760 token = 5,2 phút**
⇒ **1,48× nhanh hơn để tới cùng một chỗ** dù mỗi bước đắt hơn 17 % theo đúng cột `kt_s` của hai run
(cột `elapsed_min`, không phải phép chiếu từ bench: 286×1.627 ms = 465 s so với 165×1.904 ms = 314 s).

**Đọc các con số trên với một chân trái**: hai run này (và cả ba run `muon_lr` bên dưới, cùng mọi baseline
`accum=3` khác trong repo) chạy bằng binary **trước** bản vá quy ước bước — `warmup_steps=267` của chúng
kết thúc ở **bước 89** chứ không phải 267, nên ~30 % run nằm trong ramp thay vì ~0 %. Kết luận *tương đối*
giữa hai nhánh vẫn đứng vì chúng dùng chung một lịch (sai), nhưng "Muon vượt AdamW ở bước 70" là vượt
trong bóng của một cái ramp đã tắt sớm gấp ba lần. Chạy lại bằng binary mới sẽ ra quỹ đạo khác ở toàn bộ
khoảng đó — chưa đo lại, và không cần đo lại cho bất kỳ kết luận nào đang đứng ở đây.

### `muon_lr` có nhạy không — 15 / 30 / 60, ba run 300 bước chỉ khác nhau một con số

Bám đúng reference là `muon_lr=30` (lr của matrix = `base_lr × 30`). Hai nhánh bên cạnh:

| tới mức loss này ở bước (…) = phút | `muon_lr=15` | **`muon_lr=30`** | `muon_lr=60` | AdamW |
|---|---|---|---|---|
| 1.3000 | 141 (4,5) | 123 (3,9) | **112 (3,7)** | 183 (4,9) |
| 1.2500 | 180 (5,8) | 159 (5,0) | **144 (4,7)** | 265 (7,2) |
| 1.2288 (= best của AdamW) | 198 (6,4) | **165 (5,2)** | 165 (5,4) | 286 (7,7) |
| 1.1800 | 286 (9,3) | 255 (8,1) | **244 (8,0)** | >300 |
| loss ở bước 300 | 1.1836 | 1.1705 | **1.1659** | 1.2382 |

Ba điều rút ra:

* **30 không phải một điểm sắc**: 15 → 60 là một đường cong thoải, một phía của 30 mất ~0,013 loss,
  phía kia được ~0,005. Nhảy từ 30 lên 60 lời **9 % số bước** để tới 1.2500 (159 → 144), và tới đúng mức loss tốt
  nhất của AdamW thì *hoàn vốn* (cùng bước 165) — nghĩa là tham số
  này *không* cần chỉnh-tinh, và dùng nguyên giá trị của reference là đủ.
* **Lợi thế so với AdamW không đến từ việc chọn lr**: cả ba nhánh Muon đều thắng AdamW ở mọi mốc từ
  1.2500 trở xuống, kể cả nhánh lr=15 (bị phạt nặng về lr) vẫn đạt 1.2288 ở phút 6,4 so với 7,7.
* **kt/s không đổi theo lr** (3,115 / 3,226 / 3,152 — trong nhiễu session): Muon làm đúng lượng việc
  bất kể hệ số, nên khoản đắt ở trên là *giá của thuật toán*, không phải của một lr quá tay.

### Giá của Newton-Schulz, đo riêng bằng `bench=1`

cùng shape, 5 warm + 15 timed:

| nhánh | ms/bước | kt/s | vram |
|---|---|---|---|
| AdamW | 1560,8 | 3.94 | 5.07 |
| Muon, `muon_ns_steps=0` (chỉ momentum + chuẩn hoá) | 1584,9 | 3.88 | 4.76 |
| Muon, `muon_ns_steps=3` | 1769,1 | 3.47 | 4.76 |
| Muon, `muon_ns_steps=5` (mặc định) | **1878,4** | 3.27 | 4.76 |

NS = **293,5 ms cho 5 vòng = 58,7 ms/vòng**, và tuyến tính thật (3 vòng → 184,2 ms). Phép tính thuận
khớp: 72 ma trận × `30·min²·max` = **1,958 TFLOP/bước**, chia cho 0,2935 s ra **6,67 TFLOP/s fp32**
— ~53% peak của 3060, đúng mức `sgemm` thuần fp32 đạt được với các GEMM 768³ mà
`CUBLAS_PEDANTIC_MATH` bắt buộc. Nghĩa là **khoản 0,32 s/bước là giá của thuật toán, không phải của
cài đặt**; muốn rẻ hơn phải giảm `muon_ns_steps` (3 vòng vẫn giữ median spectrum 0.85–0.98, chỉ mất
độ phẳng ở đáy dải) hoặc chạy NS trên bf16 — thứ T4 (sm_75) không có.

Bộ nhớ: 8 B/param (m,v) → **4 B/param (một buffer)** trên 44% tham số ⇒ −0,32 GB state ở 191 M
(khớp từng chữ số với `plan=1`), và loss thấp hơn ở cùng số token.

**Và nó cộng dồn được với ZeRO-1.** Bản đầu từ chối `opt=muon && world>1` (rc=2, ngay trước fork) vì
Newton-Schulz cần *cả* ma trận trong tay một rank còn ZeRO-1 cắt vector phẳng ở phần tử bất kỳ. Đã
giải bằng **sở hữu theo ma trận**, mà không phải đổi cách shard: `ddp::align_cut()` dời điểm cắt ra khỏi
mọi ma trận Muon (mục DP), `Muon::init()` chỉ cấp buffer + scratch cho ma trận rơi trọn bên rank
mình (`it.mine`, `muon.cu:117`), `gsq()`/`apply()` bỏ qua phần còn lại nên **không một phép NS nào
chạy hai lần**, còn buffer đi `ckpt_last.pt.mub.r{0,1}` thay vì `.mub`. Trên shape gate
(742.656 param, 12 ma trận = 393.216 = 53 %): rank 0 chạy **10** ma trận cho 262.144 param, rank 1
chạy **2** cho 131.072, hai tập tên **rời nhau và hợp lại đúng bằng** tập ma trận của run `world=1`.
Vì buffer chỉ tồn tại ở rank sở hữu, state optimizer mỗi card xuống
**3,12 B/param** (0,56·8 + 0,44·4, rồi chia hai) thay vì 4 ⇒ **12 → 11,1 B/param/rank**, tức
0,71 → **~0,55 GB** Adam+Muon state mỗi card trên shape 191 M. Cái *thật sự* được chia đôi là 15 GEMM
fp32/ma trận/bước: mỗi rank chỉ làm NS trên ma trận mình sở hữu. Nhưng giá của NS không tỉ lệ với
*số* ma trận (`ffn.key`/`ffn.value` `[4C,C]` đắt gấp 4 lần một ma trận backbone `[C,C]`), nên 36/36
ma trận **không** đồng nghĩa 147/147 ms — con số thật phải đo trên 2× T4, chưa phải phép nhân.

### Ba cổng mới, đều xanh

```sh
python3 tests/muon_check.py            # (6) quỹ đạo NS == công thức reference, từng phần tử
python3 tests/muon_resume.py           # (7) .mub save/load/guard + vị trí dữ liệu khi resume
python3 tests/muon_dp.py               # (8) Muon trên world=2: dịch điểm cắt, sở hữu, .mub.rN, guard
```

`muon_check.py` chạy 2 bước thật với `muoncheck=2`, dump với mỗi ma trận **grad · buffer trước bước
· kết quả NS**, rồi dựng lại `u` và chạy `zeropower_via_newtonschulz5` bằng numpy để so từng phần tử:
**7,749e-07** trên cả 24 ma trận (cửa `1e-4`) — và chạy ở **bước 2 chứ không phải bước 1** vì
`ffn.value` zero-init làm grad của `ffn.key` bằng 0 ở bước 1, tức là đúng cái đường *transpose*
(`[4D,D]`, rows>cols) không được kiểm chứng. Cổng thứ hai là phổ giá trị kỳ dị: trong dải mà gradient
thực sự có hạng, `p10 0,694…0,715 · median 0,83…0,96 · max 1,202` (điều kiện của gradient trong cùng
dải lên tới 98) — tức NS làm phẳng thật, không chỉ "trùng công thức". Năm biến thể
(`muon_nesterov=0`, `muon_ns_steps=3`, `muon_momentum_warmup=1`, `muon_momentum=0`) đều PASS.
`muon_resume.py` kiểm `.mub` được ghi (28.312.492 B / 24 buffer, header `ver=2 world=1 rank=0`), được
đọc lại đủ 24/24, và — mấu chốt — **cái buffer mà bước resume đầu tiên đang dùng chính là từng byte
trong file**: chạy với
`muoncheck=1` để dump buffer *trước bước* ngay trong tiến trình đang chạy, so với payload của `.mub`
⇒ **24/24 khớp từng bit**; xoá `.mub` đi thì dump cùng vị trí đó là **24/24 số 0**. So với curve:
resume hai lần cùng một checkpoint lệch **2,4–3,7e-04** ở các bước sau (sàn nhiễu thật của fp32 giữa
hai tiến trình, không phải lệch thuật toán), có `.mub` so với xoá `.mub` lệch **2,7–3,1e-03 = 7–13×
sàn** ⇒ buffer không phải code chết. Cặp weights/buffer lệch step bị **từ chối** (rc=2).

Cổng này trước đó so loss bằng dòng `[step N] loss=` trên stdout, tức **4 chữ số thập phân** — đúng
cái độ phân giải làm cho cả sàn nhiễu lẫn hiệu ứng `.mub` lẫn vào nhau (đọc ở `tests/muon_resume.py`).
Giờ nó đọc `train_log.csv` (6 chữ số) và mỗi run một `out_dir` mới toanh, vì resume mở csv ở chế độ
append nên dùng lại thư mục là trộn số của đoạn cũ vào phép so. Đổi thang đo cũng lộ luôn một bug của
chính test: nhánh "xoá `.mub`" bị chạy *sau* khi file đã được đặt lại chỗ, nên nó so hai run giống
nhau và báo hiệu ứng = 0; check `[bytes]` (buffer khớp từng bit / toàn số 0) là thứ khiến kiểu lỗi đó
không qua được nữa.

Và vì `advance()` có hai nhánh, gate nhận corpus thật qua `SOW_DATA=/path/to/tokens.bin` để chạy thêm
`[stream/real]`: trên `math_add8m.bin`, `steps=4` + resume `steps=4` khớp với `steps=8` một mạch ở
**2,01e-07**, kèm đòi hỏi dòng `[data] sampler walked N windows forward` phải có.

Cổng 6 cũng là nơi lộ ra hai bug thật: scratch `sc_n` cấp thiếu một phần tử (CUDA `invalid argument`),
và — nặng hơn — block của `k_layout` là `dim3(32,8)` trong khi tile shared là `32×32`, nên **3/4 tile
không bao giờ được ghi**: ma trận cao (rows>cols) nhận dữ liệu rác, biến thiên tới NaN ở `ns_steps=5`.
Không có dump từng phần tử thì bug đó chỉ hiện ra thành loss NaN sau vài trăm bước.

**Cổng 8 (`muon_dp.py`, sáu nhánh)** là nơi chứng minh sở-hữu-theo-ma-trận, trên shape
742.656 param có 12 ma trận Muon = 393.216 param (53 %):

* `[align/adamw]` — `whole` rỗng thì điểm cắt **không** dịch: log `world=2` không có dòng `cut moved`,
  `own=[0,371328)` đúng bằng `n/2`, và `dpcheck` vẫn xanh (grads `max|d|` **1,19e-07** với sàn nhiễu
  **1,49e-07**, weights **6,0e-08** với sàn **1,5e-08**). Không có nhánh này thì mọi số Muon bên dưới
  có thể là một regression mà đường AdamW gánh ngầm.
* `[align/muon]` — với Muon thì điểm cắt **dịch thật**: `-22.656` phần tử, `own=[0,348672)` /
  `peer=[348672,742656)`; `dpcheck` vẫn xanh (grads **1,79e-07** = đúng sàn, weights **6,0e-08** vs sàn
  **6,3e-08**); và `ckpt_last.pt.mub.r0` + `.r1` chứa **10 + 2** slice, **giao nhau 0**, **hợp lại đúng
  bằng** tập 12 tên của file `world=1` — không ma trận nào chạy NS hai lần, không ma trận nào rơi giữa
  hai rank.
* `[cut]` — nhánh của knob `zero_cut=`: `ns` trên cùng shape cắt tại **239.488** (midpoint 371.328,
  dịch **-131.840**), rank 0 chạy **6/12** ma trận cho **50,0 %** chi phí NS, và `dpcheck` **vẫn** xanh
  (grads **1,79e-07** = đúng sàn, weights **6,1e-08** vs sàn **6,0e-08**) — cái cân bằng mới không đổi
  số học; slice hai rank vẫn **rời nhau** và mỗi rank in **đúng** 6 ma trận của mình.
  `zero_cut=239487` (một phần tử lọt *vào trong* ma trận) bị `align_cut()` dịch ngược ra ngoài ⇒
  `own=[0,239488)`, vẫn 6/12 — quy tắc đúng đắn thắng yêu cầu của người dùng. Và `zero_cut=ns` dưới
  `opt=adamw` **từ chối rc=2** ("zero_cut=ns has nothing to balance") thay vì âm thầm trả về midpoint.
* `[bytes]` — bước resume *đầu tiên* của một run `world=2` tối ưu bằng byte của rank nó: **12/12 slice
  khớp từng bit** với seed `.mub` (rank 0 10/10, rank 1 2/2), và khi dời file seed đi thì **12/12 là số
  0** kèm dòng "Muon momentum starts fresh".
* `[stream]` — đường đi của một người dùng Kaggle (pre-train một card rồi nhân đôi): checkpoint
  `world=1` (weights + `.mub` nguyên model) nạp vào run `world=2`, 3 run một mạch + 2 run cắt,
  worst split-vs-unbroken **3,9–6,8e-03** = **0,8–1,1×** sàn trong-cùng-đường **3,5–5,9e-03**.
* `[guard]` — ba trường hợp đều **rc=2**: rank 0 nhận file của rank 1 ("rank 1's buffer file, this is
  rank 0"), `world=1` nhận file `.mub.r0` ("was written by world=2, this run is world=1"), và một resume
  `world=2` chỉ tìm thấy **một nửa** cặp `.mub.rN` ("the world=2 save was interrupted") — nửa cặp nghĩa
  là một rank mang momentum history còn rank kia chạy số 0, tức là hai đường tròn trịa khác nhau.

Nhánh `[stream]` phải sửa một lần vì **chính phép đo của nó**, không phải vì engine: bản đầu lấy sàn
nhiễu từ **một** cặp hai-run-một-mạch, và Muon ở `lr=1,8e-02` hỗn loạn đủ để cặp đó cho ra 7,9e-03 rồi
1,3e-03 ở hai lần chạy liền nhau — tức cái sàn tự nó là một mẫu đuôi của phân phối, và cửa `4×sàn` lật
mặt (đã FAIL ở đúng 4,0×). Giờ cả hai phía dùng cùng một estimator: **max trên mọi cặp** (4 cặp
cùng đường: 3 unbroken + 2 split, và 6 cặp chéo), tỷ số mới ổn định 0,8–1,1× qua bốn lần chạy gate liền nhau.
Cửa *tuyệt đối* `3e-02` vẫn ở đó vì thứ nhánh này bắt là **bug re-seed sampler** (loss 3,4 vs 7,0, cỡ
50 %), không phải chữ số cuối của một quỹ đạo hỗn loạn. Ba nhánh `[guard]` cũng để lộ một lỗ hổng vận
hành: rank bị từ chối thoát ngay, còn peer không có teardown cho bạn đã chết nên nó spin tới hết
`barrier` timeout 300 s — test phải poll dòng từ chối rồi `killpg`. **Đã vá**: mục *Một rank chết lúc
resume* ở trên, và `tests/dp_teardown.py` giữ nó dưới 30 s thay vì 300.

### Chưa làm (và vì sao số ở trên là *khá bảo thủ*)

Reference chạy Muon *kèm* ba thay đổi mà engine này chưa có: **Adam lr 0.3 cho `wte`, 0.002 cho
`lm_head`**, `betas=(0.9,0.95)` cho mọi nhánh Adam, và **không clip** gradient. Ở đây nửa AdamW vẫn
dùng 6e-4 theo lịch cũ và clip 1.0 vẫn áp cho cả hai (với Muon, clip chỉ đổi cách *trộn* các bước
trong buffer, vì trong một bước cập nhật của Muon bất biến với tỉ lệ của `g`). Vì thế 1,48× là lợi
thế của riêng cơ chế orthogonalisation: nhánh `muon_lr=15` — bị phạt nặng về lr — vẫn tới 1.2288 ở
phút 6,4 so với 7,7 của AdamW, và chưa tính phần lr của embedding.

## Trần 4B–7B trên 2× T4, và những gì còn thiếu

T4 16 GB dùng được ~14 GB; một rank phải chứa **state tĩnh + một graph**:

| | 1 rank | 2 rank + ZeRO-1 (12 B/param/rank) |
|---|---|---|
| fp32 AdamW, chỉ tính state | **~0.94 B** | ~1.25 B |

4 B cần **64 GB** state, 7 B cần **112 GB**, trong khi 2× T4 có ~28 GB ⇒ **4–7 B không chạy được bằng
fp32 AdamW thông thường**. Thang dung lượng đo ở trên khớp phép tính: 584 M đã ngốn 10.68 GB peak.

Đường đi tới 4–7 B, theo độ lợi (cột `[built]` đã có trong engine, `[missing]` thì không):

* `[built]` `grad_ckpt=1` — activation O(L) → O(1), −46…−59% peak với −22% kt/s.
* `[built]` caching allocator — reserved bám live, thêm ~2.5 GB headroom cho graph.
* `[built]` `accum=N` — global batch không tốn VRAM: trên T4, 2048 → 6144 token/step đổi từ
  2,27 → **2,15 kt/s (−5 %) với peak không đổi 4,77 GB**; trên 3060 là 3,84 → 3,90 (+1,6 %, trong nhiễu session).
* `[built]` **data-parallel 2 rank + ZeRO-1** (`world=2`) — 16 → 12 B/param/rank, Adam state
  1,42 → **0,71 GB mỗi card**, `plan=1` in giới hạn 1,25 B như một con số đã dựng xong. Collective
  tự viết qua `/dev/shm` + `cudaHostRegister` (không NCCL, không cần P2P), và **đã được chứng minh
  là đúng bằng số** qua cổng `dpcheck` trên cả hai máy. Về tốc độ, câu cũ ("tổng hai rank **2,09 kt/s** so
  với 2,23 của một rank, ~1,09 s/rank/bước trôi vào host") là hiệu số của **hai shape khác nhau**; với sàn
  `w1` cùng đúng shape per-rank thì hai rank đạt **1,85×** (3,84 so với 2,07 kt/s trên 2× T4, xem mục DP).
  Lý do dùng nó vẫn là **chỗ chứa** trước, tốc độ sau: cùng shape per-rank, `world=2` còn 4,34 GB/rank
  trong khi `w1` ngốn 5,05 GB.
* `[built]` **`opt=muon`** — state của 72 ma trận (44 % tham số) xuống **4 B/param** thay vì 8, vì
  Muon chỉ giữ một buffer momentum. Trên L12/D768 đó là −0,32 GB graph tĩnh (2,85 → 2,53) và **nhanh
  hơn 1,48×** tới cùng một loss, và chỉ −15 % kt/s. Nó *không* một mình nâng trần 4–7 B: `emb` + `head`
  chiếm 52,7 % tham số vẫn nằm lại AdamW — mà 52,7 % đó là hệ quả của **`vocab_size=65536`**, không phải
  của kiến trúc: qua `vocab_map` compact (§D) `emb`+`head` còn **0,37 %** và đúng 72 ma trận Muon nắm
  **93,6 %** tham số (84.934.656) thay vì 44 %, tức câu "Muon không tự mình nâng trần" là phát biểu về
  một shape mà 2.1 **không** deploy.
* `[built]` **`opt=muon` trên `world=2`** — Newton-Schulz cần cả ma trận trong một rank, nên đơn vị
  shard của Muon là *cả ma trận* chứ không phải phần tử: `ddp::align_cut()` dời điểm cắt phẳng ra
  khỏi mọi ma trận Muon, mỗi rank chỉ cấp buffer và chạy NS cho phần mình sở hữu, state đi
  `ckpt_last.pt.mub.r{0,1}`. Hai đường tiết kiệm vì thế **cộng dồn**: 12 → **11,1 B/param/rank**
  (0,71 → ~0,55 GB state mỗi card trên shape 191 M) và 72 phép NS chia đôi cho hai card. *Chưa đo*:
  kt/s thật của nhánh này trên 2× T4 — giá NS không tỉ lệ với số ma trận nên "10/2 trên shape nhỏ"
  không nói trước được gì về 72 ma trận thật.
* `[built]` **overlap exchange với backward (bucketed)** — `overlap=1 ring= win_mb=`: ring slot +
  counter cộng dồn thay hai barrier mỗi window, `pend[]/fin[]` làm cổng release, một `cudaEvent` nối
  stream copy vào stream tính. Đổi **lịch** của các bản copy, không đổi số học (`dpcheck` và
  `tests/dp_overlap.py` chốt cả hai chiều). Trên máy dev một card: `xchg` host 44,3 → 32,9 ms và
  13,75 → 15,85 kt/s; **độ sâu ring nào đáng thì phải đo trên 2× T4** vì ở đây hai rank xé nhau một GPU.
  Barrier vẫn còn đúng phần của nó: 164 ms của rank 0 là giá tấm card chậm hơn, không phải của protocol.
* `[built]` **số đo T4 của chính overlap** — `runs/kaggle-overlap-t4.log` (28/10). Kết luận đổi tên
  việc còn lại: `w1` **2.963,2 ms/bước · 2,07 kt/s** ⇒ hai rank **3,84 kt/s = 1,85×** cái sàn đó
  (nghiệm thu của C, ĐẠT); overlap chỉ mua **+1,9 %** vì **ngân sách staging 32 MB bị chia cho ring**,
  nên tỉ lệ window rời sớm ≈ 1/23 **không đổi theo `ring`**; nâng ngân sách (`win_mb=16 ring=23`,
  736 MB pinned) thì đạt **23/23** — đã kiểm chứng trên máy này ở đúng 191 M params, chưa trên T4.
* `[missing]` **nhánh ngân sách trên T4** — `--set ovl=1` là đủ: `2,8,23@16` đã thành danh sách nhánh mặc
  định của harness. Nếu `counter wait` của cả hai rank rơi theo như trên 3060
  (**918,8 / 912,1 → 451,8 / 397,4 ms**) thì phần exchange ẩn được vào `bwd` (1.730 ms host / 2.231 ms
  gpu) là đáng kể, và con số kt/s của `world=2` viết lại. Region 736 MB nằm vừa trong `/dev/shm` 14 GB
  của Kaggle. Barrier thì đã backoff (`sched_yield` sau 1 K vòng, `usleep(20)` sau 8 K) **và** đã xuống
  còn đúng một lần chờ mỗi step ở cả hai mode, nên thứ còn lại của nó không phải code mà là **độ lệch
  tốc độ hai tấm card** — overlap đổi được người chờ, không đổi được tổng thời gian chờ khi hai card
  chạy nhanh chậm khác nhau (log 28/10: lần này **rank 1** là card nhanh, `counter wait` 586–712 ms của
  nó so với 365–380 ms của rank 0).
* `[built]` **master ternary int8 + gradient lượng tử hoá + Adafactor factored** — P3 của **PLAN 12.2**:
  `int8_master=1` (codes 1 B/param trên **đúng** tập `muon_takes`, per-row `scale = absmax/127`, gate
  `tests/int8_master.py` + `tests/gradcheck.cu [tern8-drift]`), `int8_sr=1` **mặc định bật** vì thiếu dither thì
  **12/16 ma trận đứng yên hoàn toàn** (dưới nửa quantum, `lr_init` nhân 10 và bước nhân 80 đều vô hiệu),
  `grad_stream=1 gs_rows=512` (2b-i: một lát mỗi lần, **byte đã gate: `buf 839 → 815` và không đổi theo
  `gs_rows`**), và `opt=adafactor` (state `(rows+cols)·4` B, ngưỡng 128; **Δ −25,43 GiB/rank ở 13B** —
  `plan=1` in 148,90 → 123,47). **Chưa xong**: 2b-ii (`accum>1` / `world=2` / `grad_clip>0` — engine
  `exit(2)` ba cánh đó) ⇒ −49,5 mới là *giá của thiết kế*, chưa phải số đo trên card; và
  `int8_master=1 + world>1` **bị từ chối** vì trao đổi weight của DP vẫn chép `t->d` fp32.
* `[built]` **state fp32 của optimizer rời khỏi card** — không bằng offload CPU mà bằng **Adafactor
  factored** (`opt=adafactor`, 07/11) và bằng `ckpt_offload=1` cho boundary (P1, 03/11). Offload
  `m,v` về host *cho AdamW* vẫn `[missing]`: chưa ai cần, vì 25,5 GiB/rank của recipe Muon xuống
  0,02 GiB/rank bằng một dòng `opt=` chứ không bằng PCIe traffic.

Đã đo trên 2.1 (BENCH §2c): `grad_cp` −25…33% kt/s trên 2× T4, `zero_opt` = 12 B/param/rank. Tỉ lệ
fp32 T4/3060 **đo thật trên engine này là ~0.59** (2048 token/mb: 3.84 → 2.27 kt/s), không phải 0.41
chiếu từ nhánh không checkpointing của 2.1 — xem mục "Số đo thật trên Kaggle" bên dưới. Một rank T4
dùng `grad_ckpt=1` chạy **2,15–2,27 kt/s** ⇒ một phiên Kaggle ~11,5 h ăn **~0,6 epoch**, và một epoch
trọn cần **hai rank cùng train**. Vế đó **đã đổi chiều** sau run 28/10: trên đúng cặp T4, `w1` (một rank,
cùng đúng shape per-rank) là 2,07 kt/s còn hai rank là **3,84 kt/s = 1,85×**, nên "một epoch trong một
phiên" từ bài toán *card thứ hai có đáng không* thành bài toán *nộp run nào*. Áp 1,85× vào đường đã đo
**54,07 M token trong 6,70 h** ở 2,24 kt/s trung bình (`runs/kaggle-t4-epoch.log`, 0,37 epoch/phiên) thì
một phiên hai rank ăn **cỡ 0,7 epoch**. Card thứ hai để *chấm điểm* vẫn là một lựa chọn hợp lệ, nhưng lý
do chọn nó không còn là "train hai rank chậm hơn một rank" nữa. Hai phiên nối tiếp nhau (resume qua
`SWOD`) vì thế vẫn là đường thực tế cho 145 M token — chỉ là nay đã có thêm một đường nhanh gấp ~1,85×
mỗi phiên.

## Chạy trên Kaggle — 2× Tesla T4, một lệnh

Kernel *script* của Kaggle là **một file duy nhất, ≤ 1 MB, không đọc được file bên cạnh**, nên
`scripts/kaggle_push.py` gói cả cây C/C++/CUDA (Makefile, `src/*.cu|.h`, gradcheck, ckpt_equiv,
vocab_check + cổng `vocab_map.py`, sowc2pt + bundle chấm điểm của 2.1, **và `data_pkg/vocab_map.npz`
của 2.1** — 3,6 KB, mang đi vô điều kiện vì `vocab_map=auto` phải giải được cả khi `do_eval=0`) thành
một blob tar+gzip+base64 (~0,89 MB cả kernel khi bundle chấm điểm bật, tức còn ~11 % trước trần 1 MB),
giải nén ngay trên card rồi build.

```sh
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-t4x2 \
    --dataset tritueviet/sow-math-add8m-data --set train_steps=200
KG=../../2.1/sow-math/scripts/kg.py
python3 $KG --account 1 watch  tritueviet/sow-math-22-t4x2 --interval 180
python3 $KG --account 1 log    tritueviet/sow-math-22-t4x2 > runs/kaggle-t4x2-v2.log
python3 $KG --account 1 output tritueviet/sow-math-22-t4x2 -o kernel_out_22   # tải .pt/.pth nếu cần

# chấm 500 câu ở kernel RIÊNG, gắn output của kernel train làm input — một bug bundle
# sẽ không đốt luôn 15 phút train (đúng điều đã xảy ra ở run v2):
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-t4-eval \
    --dataset tritueviet/sow-math-add8m-data --kernel-source tritueviet/sow-math-22-t4x2 \
    --set do_plan=0 --set do_gradcheck=0 --set do_ckpt_equiv=0 --set do_bench=0 --set do_train=0 \
    --set do_eval=1 --set eval_limit=500

# thế nào là DP trên 2× T4? đúng một cái công tắc: --set world=2 (rank 0 + rank 1, mỗi card một
# rank, train_micro_bsz bây giờ là PER RANK). do_dpcheck=1 là mặc định, thêm ba run nhỏ đối chiếu.
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-dp1 \
    --dataset tritueviet/sow-math-add8m-data \
    --set world=2 --set out_dir=/kaggle/working/dp1 --set exit_tokens=819200 \
    --set train_steps=200 --set save_every=100 --set train_micro_bsz=4 --set train_ctx_len=512 \
    --set do_bench=0 --set do_eval=0

# câu hỏi mở lớn nhất (C trong Tracking): ms/bước của world=2 nằm ở đâu. `phases=1` bật bảng phân
# tách cho cả hai rank, in theo log_every — thêm đúng một cudaDeviceSynchronize mỗi step (+0,2 %).
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-phases-t4 \
    --dataset tritueviet/sow-math-add8m-data \
    --set world=2 --set phases=1 --set train_micro_bsz=4 --set train_ctx_len=512 \
    --set train_steps=200 --set save_every=0 --set do_bench=0 --set do_eval=0 \
    --set out_dir=/kaggle/working/ph1

# bảng đó trả lời: `data` 468 ms là pha to nhất, và card ngồi không trong lúc đó. `probe=1` thêm leg
# 5b — bốn nhánh cùng shape để quy kết (`syn` không corpus / `pf` data_warm=1 / `ram` data_warm=2 /
# `w1` một rank), mỗi nhánh 60 bước và tự in bảng phase của nó. ĐÃ CHẠY ba nhánh đầu:
# `runs/kaggle-datawarm-t4.log` — warm=0 2,99 kt/s với `data 1.950 ms`, cả ba nhánh còn lại ~4,2
# (+40 %), loss lệch 1e-4 ⇒ knob không đổi số học.
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-datawarm-t4 \
    --dataset tritueviet/sow-math-add8m-data \
    --set world=2 --set phases=1 --set probe=1 --set train_steps=10 --set save_every=0 \
    --set do_gradcheck=0 --set do_ckpt_equiv=0 --set do_bench=0 --set do_eval=0

# `ovl=1` thêm leg 5c — đo exchange overlap trên đúng hai card: `x0` (overlap=0), một nhánh cho mỗi độ
# sâu ring trong `ovl_ring` (mặc định "2,8"), và `w1` = MỘT rank cùng shape per-rank, tức cái sàn mà
# nghiệm thu của C thiếu. Mỗi nhánh in `[dp] overlap` + `[ddp] rank 0` rồi **đủ cả hai rank** (`[phase]`
# và `[phase r1]`, mỗi cái là bốn dòng: bảng / accounted / barrier / counter wait) và dòng `[step]` cuối.
# Số quyết định: "E of T gradient window(s) per step", `exchange+norm host time`, `counter wait`, `kt/s`.
# ĐÃ NỘP 28/10 (trước đó diễn tập đúng kernel này với SOW22_WORK + sm=86, bốn nhánh rc=0):
# `tritueviet/sow-math-22-overlap-t4`.
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-overlap-t4 \
    --dataset tritueviet/sow-math-add8m-data \
    --set world=2 --set phases=1 --set ovl=1 --set ovl_steps=40 --set ovl_ring=2,8 \
    --set do_gradcheck=0 --set do_ckpt_equiv=0 --set do_bench=0 --set do_eval=0 --set do_train=0

# `vocab_map=auto` = shape deploy của 2.1 (compact 65536 → 221, 90.760.704 param) thay vì V=65536:
# map đến từ blob, `model_args()` BỎ `vocab_size=` (map đặt V, và engine từ chối một V cầm tay xung đột),
# mỗi checkpoint kèm một `<ckpt>.vmap`, và leg 5g yêu cầu nó như yêu cầu `.r{0,1}.swod`.
# Cổng 13 là leg MẶC ĐỊNH của kernel (`do_vocab_map=1`, leg 3c) và tự skip rc=0 khi không mount corpus —
# và nó đòi `build/vocab_check`, cái mà `make all` KHÔNG build — nên từ trước tới nay leg 3c in đúng một
# dòng "build/vocab_check missing" rồi skip im lặng trên MỌI kernel (leg 1 giờ build nó luôn).
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-v221-t4 \
    --dataset tritueviet/sow-math-add8m-data \
    --set vocab_map=auto --set world=2 --set train_zero_cut=ns --set train_steps=200 \
    --set save_every=100 --set out_dir=/kaggle/working/v221

# Corpus cho một account KHÔNG phải chủ dataset: `hf_token`. Kaggle không cho attach dataset private
# của người khác, và account 3 (`vutuong123`) cũng không tạo được dataset riêng — 403, cần phone
# verification (2.1 `RUNS.md` §17.2, chính chỗ đó đã chọn đường Hub cho 2.1). `hf_fetch()` kéo
# `data_pkg/math_add8m.bin` (290.958.068 B) từ repo private `tritueviet/sow-math` rồi đặt `data=` vào
# cache path — chạy mà KHÔNG có `--dataset`. Token chỉ nằm trong nguồn kernel (private): `[cfg]` của log
# in `hf_token=<37 chars, not printed>` và echo lúc generate cũng redact, vì log của phiên là file commit
# vào `runs/` — một credential nằm trong đó là một lần lộ, không phải một lần phiền.
python3 scripts/kaggle_push.py --account 3 --slug sow-math-22-v221-qual-t4 \
    --set vocab_map=auto --set hf_token=$HF_TOKEN \
    --set world=2 --set train_opt=muon --set train_zero_cut=ns --set train_steps=11797 \
    --set save_every=500 --set eval_limit=500 --set do_bench=0
```

`scale=1` là leg 8 — leg duy nhất hỏi "**một card 16 GB chạy được model to cỡ nào**" và
"13 B thì cần gì", vì mọi leg trước đo ở shape deploy 191 M và các con số 13 B trong PLAN §12.1 là
số học trên host. Mỗi arm là một cặp, và cặp đó **cố ý không cổng ở bước đo**:

```sh
# trần 16 GB đo thật + tám bậc thang 13 B (host-only, không tốn GPU phút nào)
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-scale16-t4 \
    --dataset tritueviet/sow-math-add8m-data \
    --set vocab_map=auto --set scale=1 --set scale_groups=fit16,plan13 \
    --set do_gradcheck=0 --set do_ckpt_equiv=0 --set do_vocab_map=0 --set do_dpcheck=0 \
    --set do_bench=0 --set do_train=0 --set do_eval=0

# world=2 trên hai card THẬT cho từng optimizer + hai arm engine từ chối cố ý (guard int8/grad_stream
# ở world>1 chưa từng thấy firing trên T4 — một cái guard chỉ là guard khi ai đó chứng kiến nó chặn)
python3 scripts/kaggle_push.py --account 2 --slug sow-math-22-dpp3-t4 \
    --set vocab_map=auto --set hf_token=$HF_TOKEN \
    --set scale=1 --set scale_groups=dp,plan13 --set do_bench=0 --set do_train=0 --set do_eval=0 \
    --set do_gradcheck=0 --set do_ckpt_equiv=0 --set do_vocab_map=0 --set do_dpcheck=0

# nhóm đối chứng `over` + ctx dài: model nói 16,38 GiB mà card vẫn chạy ⇒ model BẢO THỦ, và đó là
# lỗi duy nhất đáng lỗi ở cái thang này (dưới 14,56 là ship được). `over` phải chạy KHÔNG cổng thì
# cổng mới không được làm chứng cho chính nó.
python3 scripts/kaggle_push.py --account 3 --slug sow-math-22-scaleover-t4 \
    --set vocab_map=auto --set hf_token=$HF_TOKEN \
    --set scale=1 --set scale_groups=over,long --set do_bench=0 --set do_train=0 --set do_eval=0 \
    --set do_gradcheck=0 --set do_ckpt_equiv=0 --set do_vocab_map=0 --set do_dpcheck=0

# G0 + mục 4 §12.6 — một kernel 5 phút trả lời cả hai: leg `6i` `[occ]` (register/spill/block-resident
# của wkv7_fwd và wkv7_bwd, hỏi driver chứ không ước từ register) và leg `6m` `[mem]` (MemAvailable thấp
# nhất + VmHWM từng rank khi `ckpt_offload` bật/tắt, world=2). `suite=1` kèm theo để `make test` chạy
# trên đúng phần cứng deploy; `PTXASV=1` phải đặt từ lệnh build **đầu tiên** vì make không theo dõi
# thay đổi flag, đặt ở leg test thì chỉ in "0 bytes gmem".
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-occ-g0-t4 \
    --dataset tritueviet/sow-math-add8m-data \
    --set suite=1 --set ptxasv=1 --set occ=1 --set mem=1 --set do_bench=0 --set do_train=0 --set do_eval=0

# task #25: `int8_master` ở `world=2` — hai nhóm `dp` đo trần/kt/s của int8 cạnh fp32 cùng shape, và
# suite (`[dp]` bit-for-bit giữa checkpoint ver-3 của rank 0 và dump `dpcheck` của hai rank).
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-int8-dp-t4 \
    --dataset tritueviet/sow-math-add8m-data \
    --set suite=1 --set ptxasv=1 --set scale=1 --set scale_groups=dp --set occ=0 --set mem=0 \
    --set do_bench=0 --set do_train=0 --set do_eval=0

# G3 (§12.5, gate cuối trước P4): A/B 500 câu ở **191 M**. Shape phải là shape của reference, không
# phải shape nào cũng được: L12 D768 **V65536** = 191.084.544 param, `micro_bsz=2 ctx_len=1024 accum=3
# grad_ckpt=1 zero_cut=ns data_warm=1 world=2` = **12.288 token/bước**, kế hoạch **11.797 bước** ×
# 12.288 = 144.961.536 = đúng một epoch (`exit_tokens=144953856`), `eval_limit=500` — đó nguyên văn là
# nhánh đã ra **118/500, in-range 118/118** trong `runs/kaggle-muon-anneal-t4.log`. Vì vậy **không**
# dùng `vocab_map=auto` ở đây: nó đổi model thành 90,76 M và phép so sẽ là hai model khác nhau. Mặc định
# của harness (L12/D768/V65536, ctx 1024, mb 2, accum 3) đã đúng shape; `train_extra` chỉ mang knob int8.
#   (a) `muon + fp32` = reference — **đã có 118/500**, chỉ chạy lại nếu muốn cùng một build.
#   (b) `adamw + int8 + SR`        (c) `adafactor + int8 + SR`   (master int8 *là* shadow: fp32 shadow
#       không còn tồn tại trong thiết kế P3 đã chốt, xem 12.2 P3 item 1)
# `grad_stream=0` là **bắt buộc** ở `world=2` — engine từ chối cặp đó rc=2, vì mailbox mà ZeRO-1 dùng để
# gửi grad trung bình chính là buffer 2b-i cắt bỏ (điều kiện 3 của 12.2 mục 2b; câu trả lời là 2b-ii).
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-g3-int8-adamw \
    --dataset tritueviet/sow-math-add8m-data \
    --set world=2 --set train_opt=adamw --set train_zero_cut=ns \
    --set exit_tokens=144953856 --set eval_limit=500 --set train_steps=11797 \
    --set do_bench=0 --set do_gradcheck=0 --set do_ckpt_equiv=0 --set do_vocab_map=0 --set do_dpcheck=0 \
    --set out_dir=/kaggle/working/g3_adamw \
    --set train_extra="int8_master=1 int8_sr=1 grad_stream=0"
# Chi phí thật của MỘT nhánh, tính từ số của reference: epoch 145 M token ở 3,49 kt/s (đo hôm nay với
# `int8_master=1 world=2`) = **10,3 h**, và một phiên Kaggle 12 h chỉ ăn **~0,6-0,7 epoch** (reference
# dừng ở step 8500/11797) ⇒ mỗi nhánh là HAI phiên, ~22 h card-time cho (b)+(c), chưa tính phiên chấm.
#
# Phiên thứ hai của mỗi nhánh KHÔNG truyền file nào: nó mount output của phiên 1 bằng --kernel-source
# và bật leg 5g (`resume_leg=1`). `find_checkpoint()` lấy `ckpt_last.pt` trong out_dir, không thấy thì
# glob `/kaggle/input/**/ckpt_last.pt` — tức đúng family mà phiên 1 để lại — rồi **từ chối** nếu
# `world=2` mà thiếu một trong `.r0.swod/.r1.swod` (và `.mub.r0/.mub.r1` ở `opt=muon`, `.vmap` khi
# `vocab_map` bật), vì resume nửa trạng thái thì loss vẫn đẹp mà optimizer thì một rank khởi động lại
# từ 0. `exit_tokens` phải là horizon của PLAN (leg tự suy `steps = ceil((horizon − toks0)/12288)`),
# và `out_dir` phải KHÁC phiên 1, nếu không nó tìm thấy `ckpt_last.pt` của chính mình và chạy tiếp 0 bước.
python3 scripts/kaggle_push.py --account 1 --slug sow-math-22-g3-int8-adamw-s2 \
    --dataset tritueviet/sow-math-add8m-data \
    --kernel-source tritueviet/sow-math-22-g3-int8-adamw \
    --set resume_leg=1 --set world=2 --set train_opt=adamw --set train_zero_cut=ns \
    --set exit_tokens=144953856 --set eval_limit=500 \
    --set do_bench=0 --set do_train=0 --set do_gradcheck=0 --set do_ckpt_equiv=0 \
    --set do_vocab_map=0 --set do_dpcheck=0 --set out_dir=/kaggle/working/g3_adamw_s2 \
    --set train_extra="int8_master=1 int8_sr=1 grad_stream=0"
```

Bảng arm nằm trong `SCALE_ARMS` / `PLAN13_ARMS` của `scripts/kaggle_push.py` (năm nhóm `fit16, over,
long, dp, plan13`; `scale_steps=12`, `scale_warm=3`, `scale_peak=14.56` = số GB một T4 dùng được,
đã ghi ở §bảng đo Kaggle dưới). Log về: [`runs/README.md`](runs/README.md) §Chưa có.

Thứ tự kernel chạy: (0) `nvcc --version` + `nvidia-smi -L` để biết mình đang ở đâu; (1)
`make SM=75 -j2 all` **và** `make SM=75 -j2 vocab_check` rồi **chặn** nếu `cuobjdump -lelf` không thấy
SASS sm_75 (PTX JIT lúc khởi động là một cái bẫy đắt); (2) `plan=1` — **kèm `data=`**, vì engine từ chối
một map mà không có corpus để đối `corpus_tokens` (rc=2 tại chính leg 2, và đó là cách diễn tập bắt được
nó trước khi phải trả một lần build trên T4); (3) gradcheck trên T4; (3b) ckpt_equiv trên T4; (3c) **cổng
`vocab_map`** — 36 checks, decoder + id vào model + resume guard, nguyên văn trên đúng cặp card
(§D; phiên `vutuong123/sow-math-22-v221-qual-t4` là lần **đầu tiên** leg này chạy được trên T4 — mọi
kernel trước đó in "build/vocab_check missing" rồi skip, vì `all` không build binary của cổng);
(3d) **cổng `dpcheck`** — ba run model con (`n_layer=2 n_embd=128`): `world=1` hai lần để đo **sàn nhiễu
run-to-run**, `world=2` một lần, rồi `scripts/dpcheck.py` so từng vector; (4) ma trận
throughput 9 nhánh — có cả nhánh `grad_ckpt=0`, và nhánh OOM **không** làm chết kernel vì đó cũng là
một phép đo; (5) train ngắn — `world=2` nếu bật, và khi đó một save là **ba file** (`ckpt_last.pt`
weights-only + `.r0.swod` + `.r1.swod`, 764 MB mỗi shard), **và một file thứ tư nếu chạy qua map**:
`ckpt_last.pt.vmap` — leg 5g coi nó như coi hai shard; (5h) **`scale=1` — leg 8**: mỗi arm in `plan=1 peak=14,56` rồi `bench=1`
**không cổng**, chốt bằng tám bậc thang 13 B host-only (khối lệnh ở trên); (6) `tools/sowc2pt.py` — map được **chở theo
weights** (copy `.npz` đã so sha1 với `.vmap` thành `vocab_map.npz` cạnh `.pth`, chỗ mà
`resolve_vocab_map` của 2.1 tìm; không có byte nào khớp ⇒ từ chối **trước khi** ghi `.pth`) — rồi
`sow_math_eval.py` chạy trên **card số 1**
(`CUDA_VISIBLE_DEVICES=1`) — đây là cách card thứ hai tham gia, engine vẫn một rank; (7) bảng tóm tắt.

**Diễn tập trước khi tốn quota:** `SOW22_WORK=/tmp/sow22_local python3 kernel.py` chạy đúng kernel
đó ở máy địa phương (`--set sm=86 train_steps=4 bench_steps=2 do_eval=0 eval_gpu=0`). Chính cách này
đã bắt được hai bug thật: Makefile không tạo `build/`, nên một cây sạch không link được — trên Kaggle
là chết ngay bước 1; và `-lcuda` không tồn tại trên image CUDA 12.8 của Kaggle (`/usr/local/cuda` có
`libcuda.so.1` từ driver nhưng không có symlink cho linker) — engine chỉ gọi runtime API nên đã bỏ.
Leg `ovl=1` cũng diễn tập trước khi nộp: bản đầu in **báo cáo phase của MỘT rank** (hai rank không viết
liền nhau) và in **không gì cả** khi `ovl_steps < log_every` — nhìn y hệt một nhánh không đo gì. Giờ mỗi
nhánh in đủ hai block `[phase]` / `[phase r1]` cộng dòng `[step]` cuối, và một nhánh thiếu báo cáo thì
tự nói là thiếu.

### Số đo thật trên Kaggle — 2× T4, run `sow-math-22-t4x2` (log: [`runs/kaggle-t4x2-v2.log`](runs/kaggle-t4x2-v2.log))

Shape như bảng 3060 ở trên, `sm=75`, **một rank**, card cấp `Tesla T4 15360 MiB` dùng được **14,562 GB**.
Cột cuối là tỉ số kt/s T4/3060 lấy từ [`runs/local-3060-grid-smoke.log`](runs/local-3060-grid-smoke.log)
(chạy lại đúng 9 nhánh đó trên 3060, cùng blob, cùng seed).

| token/mb | shape | ckpt | ms/step | **kt/s** | vram | peak | T4/3060 |
|---|---|---|---|---|---|---|---|
| 512 | 1×512 | 1 | 265.7 | 1.93 | 4.08 | **3.93** | 0.69× |
| 1024 | 2×512 | 1 | 466.5 | 2.19 | 4.60 | **4.21** | 0.63× |
| 2048 | 2×1024 | 1 | 903.3 | **2.27** | 5.48 | **4.77** | 0.59× |
| 2048 | 4×512 | 1 | 917.1 | 2.23 | 5.69 | **4.77** | 0.56× |
| 4096 | 2×2048 | 1 | 2016.2 | 2.03 | 6.68 | **5.89** | 0.50× |
| 6144 | 2×1024 accum3 | 1 | 2851.7 | 2.15 | 5.05 | **4.77** | 0.55× |
| 512 | 1×512 | 0 | 244.0 | 2.10 | 7.65 | 7.28 | 0.63× |
| 1024 | 2×512 | 0 | 431.1 | 2.38 | 10.74 | 10.31 | 0.57× |
| 2048 | 2×1024 | 0 | — | **OOM** | — | — | — |

* **peak VRAM giống 3060 đến từng chữ số thập phân** (3.93 / 4.21 / 4.77 / 5.89 / 7.28 / 10.31) —
  đúng như dự đoán với allocator deterministic, và là bằng chứng hai bảng so sánh được với nhau.
  kt/s thì dao động giữa session, nên chỉ so kt/s **trong cùng một run**.
* Nhánh OOM: `alloc 0.006 GB failed ... device free 0.005 / 14.562 GB`, engine reserved 14,44 GB.
  **2048 token/mb với ckpt=0 không vừa T4 16 GB** — và cũng không vừa 3060 12 GB (đúng ô đó trong lưới
  đối chứng). ckpt=0 chỉ tốn thêm **+2,5 GB ở 512 token** và **+5,5 GB ở 1024**, tức phần phải trả
  tăng theo token/mb; `grad_ckpt=1` biến nó thành O(1) và đó là lý do mọi nhánh sống được.
* **Tỉ T4/3060 ≈ 0.50–0.69 (trung vị ~0.59), không phải 0.41** như chiếu từ 2.1. Con số 0,41 của 2.1
  đo ở nhánh *không* checkpointing (graph 11,87 GB trên card 14,5 GB); với `grad_ckpt=1` engine C++
  giữ graph 4,77 GB nên T4 không bị nghẹn bộ nhớ. Chiếu trước đây (~1,6 kt/s) **bi quan ~1,4×**.
* So trực tiếp với 2.1 trên **cùng card, cùng 4096 token/mb** (BENCH §2: fp32, `grad_cp=False`,
  bsz 8): 2.1 = **1,67 kt/s · 11,87 GB**; 2.2 ckpt=1 = **2,03 kt/s · 6,68 GB** ⇒ **+22% tốc độ,
  −44% VRAM**. Đỉnh của 2.2 trên một T4 là **2,27 kt/s** ở 2048 token/mb.
* Train 200 bước · 6144 token/bước · **1.228.800 token** trong **9,48 phút**, steady **2,16 kt/s**,
  vram 5,05 GB, `buf 10068 hit 10068` (cache hit 100%). Loss 3,6275 → **1,3045**. 3060 chạy **đúng cấu
  hình đó** (cùng blob, cùng seed): bước 10 **3.6275 / 3.6275**, bước 20 **3.1148 / 3.1149**, bước 60
  **1.3676 / 1.3678**, bước 200 **1.3045 / 1.2954**. Hai bước đầu khớp nhau gần như tuyệt đối; độ lệch
  0,7 % về cuối đến từ tổng ‖g‖² cộng qua `atomicAdd` (không deterministic) — đủ để đổi hệ số clip ở
  bước có gnorm nhạy (bước 30: 9,191 trên 3060 vs 23,978 trên T4) và quỹ đạo tách nhẹ rồi tự hội tụ lại.
  Đây là cổng parity **xuyên phần cứng**, mạnh hơn cổng parity cùng card.

**Quy đổi ra phiên Kaggle** (9 h + 300 s grace, ~11,5 h dùng được, trừ build/gates/bench/eval):
ở 2,16 kt/s một phiên ăn **~89 M token = 0,61 epoch** (epoch = 144.953.856 token). Phép chiếu cũ
(0,41× × 3,84 kt/s ⇒ 1,6 kt/s ⇒ 0,44 epoch) sai vì hai lý do: engine C++ giữ graph nhỏ nên T4 không
throttling nặng như nhánh không checkpointing của 2.1, và tỉ thật là ~0,59×. Ngân sách `TOKENS`
trong `scripts/kaggle_t4x2.sh` (62,9 M = 10.240 bước = ~8,1 h) đặt theo số đo mới, giữ margin cho
build + gates + bench + eval.

Bốn bug mà **chỉ** Kaggle (hoặc diễn tập bằng blob) bắt được, đã sửa hết:

1. `Makefile` không tạo `build/` ⇒ `ld: cannot open output file build/gradcheck` trên cây sạch —
   sửa bằng order-only prerequisite `| build`.
2. `-lcuda` không link được trên image CUDA 12.8 của Kaggle (`/usr/bin/ld: cannot find -lcuda`) —
   engine chỉ gọi runtime API nên đã bỏ khỏi `LDLIBS`.
3. Bundle chấm điểm thiếu `sow_math_vocab.py` (`ModuleNotFoundError` ngay bước 6, vì danh sách file
   chép từ `2.1/scripts/make_eval_kernel.py` đã cũ — `sow_math_infer.py` giờ import thêm module đó).
   `EVAL_REL` trong `scripts/kaggle_push.py` nay liệt kê đủ 9 file, kiểm bằng cách giải nén blob rồi
   `import sow_math_eval` tại chỗ.
4. `src/ddp.cu(76): error: identifier "sched_yield" is undefined` — **ngay trên lần push DP đầu tiên**.
   Barrier của ddp gọi `sched_yield()`, mà glibc chỉ khai báo nó trong `<unistd.h>` khi
   `_GNU_SOURCE` được định nghĩa; toolchain của máy này định nghĩa `_GNU_SOURCE` hộ (nvcc kéo theo
   `<features.h>` theo cách khác), nvcc trên image Kaggle thì không. Sửa = `#include <sched.h>`
   tường minh. Không có cách địa phương nào bắt được lớp bug này: thử `-U_GNU_SOURCE` để mô phỏng thì
   libstdc++ chết trước (`<cwchar>`), nên nó chỉ lộ ra sau khi build xong 6 file còn lại — chi phí
   thật của lần sai là **~3 phút**, vì build là bước 1 của kernel.

**Cổng 500 câu đã chạy trọn trên cặp T4 đó** (kernel chấm riêng
[`runs/kaggle-t4x2-eval.log`](runs/kaggle-t4x2-eval.log), weights lấy từ output của kernel train gắn
qua `--kernel-source`, `CUDA_VISIBLE_DEVICES=1`): **1/500 = 0,20 %** ở `--bitnet` (7,4 tok/s sinh) và
**0/500** ở `--fp32-eval`, in-range 0/118 — đúng kỳ vọng của model mới **1,23 M token**; 2.1 cần
145 M token để tới 118/500. Chấm một run trọn epoch chỉ tốn **469 s trên card**, con số đáng biết khi
lên lịch run dài. Trên 3060, cùng nhánh eval đó cho **0/60** ở 1,84 M token (`runs/local-3060-grid-smoke.log`).
Thứ hai log này chứng minh là **đường ống** (`sowc2pt` → `.pth` → evaluator 2.1 nạp trên GPU thứ hai),
chưa phải chất lượng của port — chất lượng phải trả lời bằng một run scale epoch.

### Run scale trên một T4: 8.800 bước · 54,07 M token · 6,70 h, trong MỘT phiên

[`runs/kaggle-t4-epoch.log`](runs/kaggle-t4-epoch.log) — `tritueviet/sow-math-22-t4-epoch`,
`micro_bsz=2 ctx_len=1024 accum=3 grad_ckpt=1 steps=8800 save_every=500`, thế còn lại `world=1`,
một rank, một card, không resume:

| | |
|---|---|
| token | 8.800 × 6.144 = **54.067.200** = **0,373 epoch** (epoch = 144.953.856) |
| thời gian trên card | **24.163 s = 402,1 phút = 6,70 h** cho riêng phần train |
| kt/s | trung bình toàn run **2,24**; steady **2,32–2,34**; 150 bước đầu chỉ 1,43–1,77 (allocator + cache chưa ấm) |
| loss | 11,2294 → **1,0234** (ema **1,0193**), tốt nhất trong run **1,0128** ở bước 8290 |
| VRAM | vram **5,05 GB** / graph **2,85 GB** / peak **4,77 GB** — **không đổi suốt 8.800 bước**; `buf 10068 hit 10068` ở cả 880 dòng log |
| ckpt | 17 lần save (`ckpt_last.pt` 2,29 GB, xoay sang `ckpt_prev.pt`), `sow-final.pt` 764 MB |

Hai điều chỉ số đo dài mới nói được:

* **Phép chiếu phiên Kaggle đứng** — 0,373 epoch trong 6,70 h ⇒ **0,64 epoch/11,5 h**, sát con số
  0,61 suy từ lưới bench. Một epoch trọn 145 M token cần **~18 h = hai phiên**, và `save_every=500`
  là đường nối giữa hai phiên — điều kiện trước đây còn thiếu ("*nếu* resume đi tiếp đúng dòng dữ
  liệu") giờ đã là số đo: `Dataset::advance()` + check `[stream]`/`[stream/real]` ở mục Tracking A.
* **`reserved` có thể gấp đôi trong chốc lát**: dòng log bước 20 báo **vram 10,17 GB** rồi quay về
  5,05 GB ở bước 30, trong khi `peak` (live) vẫn 4,77 GB. Nghĩa là headroom của T4 phải tính cho
  *reserved tức thời*, không chỉ cho mức steady — nhánh OOM ở 2048 token/mb `ckpt=0` là cùng hiện
  tượng ở cực đoan: engine xin thêm 0,006 GB trong lúc **reserved đã ngốn 14,44/14,56 GB**, chết vì
  bộ nhớ *đã giữ* chứ không vì bộ nhớ *đang dùng* (các nhánh `ckpt=1` live chỉ 4,77 GB).

**Và chất lượng của run 54 M token đã có số** ([`runs/kaggle-t4-epoch-eval.log`](runs/kaggle-t4-epoch-eval.log),
kernel chấm `tritueviet/sow-math-22-t4-eval` nạp `sow-final.pt` từ output của kernel train qua
`--kernel-source`, `sowc2pt` → `.pth`, rồi 500 câu × 2 mode trên **card số 1**, tổng **568 s**):

| mode | exact-match | in-range (±999) | ngoài range | sinh token |
|---|---|---|---|---|
| `--bitnet` (ternary + int8, đúng đường suy luận thật) | **12/500 = 2,40 %** | **12/118 = 10,17 %** | 0/382 | 1.616 tok / 233 s = **6,9 tok/s** |
| `--fp32-eval` (weights nổi, không lượng tử hoá) | **0/500** | 0/118 | 0/382 | 8.871 tok / 272 s = **32,6 tok/s** |

Đường tiến bộ theo token gần như thẳng: 1,23 M → 1/500, **54,07 M → 12/500**, 2.1 ở 145 M → 118/500. Phép so sánh *cùng mức token* thì chưa có vì 2.1 không lưu một checkpoint
trung gian ở 54 M — thứ nói được hôm nay là port **đã học được trên phần cứng đích**, với loss cuối
run **1,0234** so với 0,8859 của 2.1 sau trọn một epoch.

Hai hiện tượng trong log đáng ghi hơn là con điểm: **mode `--fp32-eval` không dừng được** — nó sinh
gấp 5,5 lần số token cho cùng 500 câu (17,7 vs 3,2 tok/câu) và toàn bộ output là chuỗi `? ? ? ?`
không EOS, trong khi nhánh ternary thì dừng đúng; còn sai số thì *sát thật* (`723 + 909` → pred
`1630` thay vì `1632`, `-605 + 264` → `-336` thay vì `-341`), tức model đã học được số học cộng/trừ
trong range và chỉ hụt ở chữ số cuối — khác hẳn trạng thái "0/118" của run 1,23 M token.

**Mốc tham chiếu trên chính cặp T4 đó** (nguồn: [`../../2.1/sow-math/runs/README.md`](../../2.1/sow-math/runs/README.md),
trích từ log nguyên văn của run `kaggle-fp32-2gpu`): fp32 `nproc=2`, bsz 8/card, 1 epoch trọn =
17.759 bước · 145,48 M token · **559,4 phút** · **4,34 kt/s tổng hai card** (⇒ ~2,17 kt/s/rank) ·
11,87 GB/GPU · loss 11,2465 → **0,8859** · chấm `--bitnet` **118/500 = 23,60 %**, in-range 118/118 = 100 %.
Còn `BENCH §2` (một T4, fp32, `grad_cp=False`, bsz 8) là **1,67 kt/s · 11,87 GB** — 2.2 một rank đã
**vượt** con số đó ngay ở cùng mức 4096 token/mb (2,03 kt/s · 6,68 GB, xem bảng đo thật trên), và
đỉnh của nó là 2,27 kt/s ở 2048 token/mb. Khoảng cách còn lại với 4,34 kt/s không phải tốc độ/rank
(2,15 vs 2,17 — gần như bằng nhau) mà là **2.2 mới dùng một rank để train**.

**Và điểm của recipe Muon + DP ở 108 M token đã có** ([`runs/kaggle-muon-qual-t4.log`](runs/kaggle-muon-qual-t4.log),
`world=2 opt=muon zero_cut=ns steps=8800 save_every=500 eval_limit=500 do_bench=0` — **cặp card thứ bảy**
`7a8e6b76`/`18d56cd4`, train và chấm trong CÙNG một phiên, tổng **28.673 s = 7,96 h**; `train_zero_cut`
là key mới của harness vì leg 5 chưa từng truyền `zero_cut`):

| mode | exact-match | in-range (±999) | ngoài range | sinh token |
|---|---|---|---|---|
| `--bitnet` | **116/500 = 23,20 %** | **116/118 = 98,31 %** | 0/382 | 1.653 tok / 229 s = **7,2 tok/s** |
| `--fp32-eval` | **0/500** | 0/118 | 0/382 | 11.993 tok / 336 s = **35,7 tok/s** |

Đường tiến bộ theo token **bị bẻ gãy**: 1,23 M → 1/500, 54,07 M → 12/500, rồi **108,13 M → 116/500** —
điểm cuối nằm *gần như bằng* mốc 118/500 của 2.1 ở 145 M token mà chỉ cần **74 %** số token đó (chỗ "bẻ
gãy" này về sau hoá ra là **đuôi LR bị cắt**, không phải đường cong token — xem khối nghiệm thu bên dưới). Cái tạo
bước nhảy không phải token: AdamW cũng đi 54 M tới 12 câu. So với run epoch, phiên này đổi **hai biến
cùng lúc** (`opt=muon` và `world=2`, global batch 6.144 → 12.288 token), nên nó là một **recipe khác**
chứ không phải một A/B — nó nói "Muon+DP trên T4 học được, và học nhanh hơn nhiều", không nói "Muon
thắng AdamW ở cùng token cùng batch"; phép đó vẫn chưa có run nào. Loss cùng xác nhận: **0,8849**
(ema **0,8799**) ở 108,13 M, và ở **đúng mức token** của run epoch (step 4.400 × 12.288 = 54.067.200) là
**0,8803** so với **1,0234** của run đó khi kết thúc — hai run không đi chung cửa sổ, nên đây vẫn là so
sánh recipe.

**Phép nghiệm thu của bản vá — và nó lật đủ hai câu**
([`runs/kaggle-muon-anneal-t4.log`](runs/kaggle-muon-anneal-t4.log), leg `resume_leg=1` mới của harness,
`--kernel-source` mount `ckpt_last.pt` của phiên trên, `world=2 opt=muon zero_cut=ns
exit_tokens=144953856 eval_limit=500`, **cặp card thứ 13** `34eb473e`/`4acdbeb8`, **11.923 s = 3,31 h**):

| mode | exact-match | in-range (±999) | ngoài range | sinh token |
|---|---|---|---|---|
| `--bitnet` | **118/500 = 23,60 %** | **118/118 = 100,00 %** | 0/382 | 1.649 tok / 225 s = **7,3 tok/s** |
| `--fp32-eval` | **0/500** | 0/118 | 0/382 | 11.984 tok / 310 s = **38,6 tok/s** |

Cùng weights, cùng optimizer state, cùng shape, cùng corpus, cùng evaluator — chỉ khác cái đuôi: thêm
**3.297 bước** để cosine đi trọn (`[lr] cosine completes here: 144961536 tokens, lr 6.000e-04 -> 6.000e-05
at the last step`, lr nối ở **1,610e-04** đúng chỗ phiên cũ dừng). **116 → 118/118**, và hai câu lật lại
đúng là hai câu baseline sai: `-861 + 421` (ref `-440`, pred cũ `-450`) và `-73 + 920` (ref `847`, pred cũ
`857`) — cùng lệch **10** ở chữ số hàng chục, cùng là hai câu 2.1 từng mất giữa training (103/118) rồi lấy
lại khi cosine chạy xong. Ba câu đó **lúc đầu chỉ là suy luận tập hợp** (kernel anneal không truyền
`--out`, nên không có per-case json), và nó **đã được đo trực tiếp** sau này:
[`runs/kaggle-percase-t4.log`](runs/kaggle-percase-t4.log) là một kernel **chấm-only** mount đúng
`run1/sow-2.2.pth` của phiên anneal (**606 s** = 10,1 phút, cặp card thứ 14 `4706f97b`/`e909ba92`), leg 6
từ đó luôn in per-case json vào log, và `mqcmp` trên hai json trả **GAINED đúng hai câu trên / LOST 0 /
ngoài dải +0**.Cái lãi thêm của lần chấm lại này: **118/500 với in-range 118/118 reproduced trên host và cặp
card khác**, và hai số token sinh ra **trùng tuyệt đối** với lần chấm trước (1.649 và 11.984) — tức decoding
xác định, điều kiện ngầm để so sánh *từng câu một* có nghĩa. Hai hệ quả phải ghi thẳng: **(a)** thủ phạm là defect trong code, không phải
recipe — "Muon+DP lấy 116 câu bằng 74 % số token" là một **đọc sai**, vì điểm đó lấy với đuôi còn nóng;
con số deployed giờ là **118/500 ở 144,96 M token**, tức *cùng mức token* với mốc của 2.1. **(b)** Loss
gần như không nhúc nhích qua 36,8 M token anneal (ema **0,8799 → 0,8791**) trong khi điểm nhảy 2 câu, nên
ema loss không phải thước của đoạn đuôi này. Cái giá của cả kế hoạch là **7,96 + 3,31 = 11,27 h trên
card**, so ~9,3 h của epoch PyTorch 2.1 ở 4,34 kt/s: 2.2 đạt cùng điểm ở cùng token mà **chưa** cùng điểm
về giờ.

**Cái defect của phiên này — đã có nguyên nhân, đã vá, và đã đóng bằng phép nối phiên**: `exit_tokens` để mặc định
144.953.856 trong khi run chỉ ăn 108,13 M token ⇒ lịch cosine bị cắt ở ~75 % đường, lr cuối **1,42e-04**
= 2,36× `lr_final` 6e-05 (`train_log.csv` đóng ở `8800,0.884947,1.421e-04,3.886,108134400,3.837,465.800`),
còn `kaggle-t4-epoch` đặt `exit_tokens` khớp token của nó nên annealed tới 6,05e-05. Hai câu hỏi đặt ra
tại chỗ đó ("đuôi nóng đã đủ tốt, hay chính nó giữ model ở trạng thái chưa ổn định?") giờ có một nguyên
nhân **trong code** đứng sau, và nguyên nhân có hai tầng:

* **Ngọn**: `lr_at()` được gọi với `toks_per_step = B*T` (micro-batch) trong khi `tokens_seen` tăng bằng
  `B*T*accum*world`. Mọi lịch LR của repo — warmup **và** điểm bắt đầu cosine — vì thế chạy sớm gấp
  `accum*world` lần: `warmup_steps=267` kết thúc ở bước **44** trên `world=2 accum=3` (và **89** trên run
  một card), tức các baseline đã ghi trong §B/§Nghiệm thu đều được đo với warmup **ngắn 6×/3×**. A/B nội
  bộ giữa hai nhánh *vẫn hợp lệ* vì cả hai dùng chung một lịch sai; điều thay đổi là quỹ đạo của **bản
  thân lịch** khi chạy lại bằng binary mới.
* **Ngọn thứ hai, cũng là thứ khiến defect vô hình**: không có gì nói ra rằng cosine chưa chạy xong. Một
  run cắt đuôi in lr cuối trong `train_log.csv` nhưng chẳng dòng nào so nó với `lr_final`.

Bản vá (`src/train.cu:716-767` + lời gọi ở `src/train.cu:807`, `src/model.cu:306-311`, `src/model.h:102`):
một hệ số **global** cho cả hai đầu, và **năm** nhánh `[lr]` ở đầu run — phiên này sẽ in `!! this process
ends at 75% of its cosine: ... pass
exit_tokens=108134400` thay vì im lặng. Harness cũng không còn để `exit_tokens=0` mặc định nữa:
`scripts/kaggle_push.py` có `plan_tokens(steps, world)` và leg 5/5d tự render `exit_tokens` đúng bằng số
token mà **chính kế hoạch đó** ăn (`--set exit_tokens=<n>` vẫn ghi đè được, để dựng một phiên của kế hoạch
dài hơn). Cổng `tests/lr_schedule.py` chốt cả hai ngọn (xem §Test), và phép thử nghiệm thu **đã chạy xong**
trên **chính hệ hai card** (leg `resume_leg=1`, `runs/kaggle-muon-anneal-t4.log`: 3.297 bước nối tới
144.961.536 token, `[lr] cosine completes here`): **118/500, in-range 118/118 = 100 %**. Hai câu sai của
phiên này (`-861 + 421` → `-450`, `-73 + 920` → `857`) đúng là hai câu mà
2.1 đã **mất giữa training rồi lấy lại** khi cosine chạy xong (103/118 → 117/118 → 118/118) — nên câu hỏi
"đuôi nóng hay recipe" có đáp án nghiêng về đuôi, và con số deployed của 2.2 là **118/500 ở 144,96 M
token**, không phải 116 ở 108 M.

**Ngoài dải vẫn 0/382** — lần thứ năm, và đó mới là ô chất lượng còn mở: model giải **118/118** câu trong dải
nó đã thấy và không tổng hợp ra ngoài dải, đúng như AdamW 54 M và 2.1 145 M. Đó là chuyện data/recipe
(range của `ADD_base_8M` là ±999), không knob tốc độ nào trong §B/§C chạm tới được. Hai số mới từ phiên
dài: master của Muon **lượng tử hoá thưa hẳn** (`blocks.0.att.key` `-1=7,8 % / 0=84,4 % / +1=7,8 %`, so
24,6/50,8/24,6 của run AdamW 54 M) mà điểm lại cao gấp ~10 lần, và `ns` chuyển **cả Adam state** sang
rank 1 (`.r0.swod` **22 MB** vs `.r1.swod` **827 MB**, VRAM in ra 3,84/4,59 GB). Tốc độ thì đứng nguyên
qua 8.800 bước: **3,871 kt/s trung bình** (min 3,72 / max 3,90) cạnh số 40 bước của leg 5e (`xno` 3,91),
`xchg` host 245,0 + 337,6 ms không trôi, **không bước nào NaN**, và gnorm lớn nhất của cả run chính là
dòng đầu tiên được in. Chiếu ra epoch: **145,48 M token trên hai card ≈ 10,4 h** chưa tính build +
`data_warm` (AdamW `x0a` 4,12 kt/s ⇒ ~9,8 h) — con số đo thật thay cho phép ngoại suy ~18,6 h một rank.

## Test: mười ba cổng, đều xanh trên máy này — và ba cổng xanh trên T4

```sh
make test                      # (1) gradcheck, (2) ckpt_equiv, (6) muon_check, (7) muon_resume,
#                                    (8) muon_dp, (9) phases, (12) lr_schedule,
#                                    (10) dp_overlap, (11) dp_teardown, (13) vocab_map
sh tests/run_parity.sh out_parity   # (3) parity vs PyTorch 2.1 fp32-eager
./build/sow_train smoke=1 steps=300 micro_bsz=2 ctx_len=1024 accum=2 grad_ckpt=1 \
    ce_chunk=512 data=/path/math_add8m.bin out_dir=out_smoke   # (4) train thật
# (5) dpcheck: hai run world=1 (một làm sàn nhiễu) + HAI run world=2 — sàn phải lấy của cả hai đường,
#     và warmup_steps=0 vì mọi so sánh >1 bước mà còn warmup thì chỉ đo cái lịch lr (xem dpcheck.py)
tiny="n_layer=2 n_embd=128 vocab_size=1024 chunk_len=16 head_size=64 ce_chunk=512 ctx_len=64 \
      micro_bsz=1 accum=1 seed=7 dpcheck=1 steps=1 warmup_steps=0"
./build/sow_train $tiny world=1 out_dir=out_dp/ref
./build/sow_train $tiny world=1 out_dir=out_dp/ref2
./build/sow_train $tiny world=2 out_dir=out_dp/r2
./build/sow_train $tiny world=2 out_dir=out_dp/r2b
python3 scripts/dpcheck.py out_dp/ref out_dp/r2 --noise out_dp/ref2 --dp2 out_dp/r2b
```

| cổng | kết quả |
|---|---|
| `gradcheck` — finite-difference 8 họ kernel (matmul/linear/layernorm/groupnorm/time_shift/l2norm/recurrence/lora-chain) + ternary fwd/bwd | **ALL GREEN, 0 fail**; ternary fwd maxerr 7.36e-08, dW 1.02e-06, dx 6.04e-07. **Chạy lại trên sm_75 của Kaggle: ALL GREEN, 0 fail**, ternary dW **7.17e-07**, dx 6.04e-07, gemm maxerr ≤ 2.38e-07 |
| `ckpt_equiv.py` — save/resume giữa chừng, so gradient + quỹ đạo | 138 params, rel grad xấu nhất **1.076e-05** (0 over `atol 1e-6 / rtol 2e-3`, 0 grad mất), 6 step: rel loss **0**, gnorm **3.087e-06** → **PASS**. Trên T4: **PASS**, rel grad xấu nhất **1.835e-05**, 0 mất / 0 fail, rel loss 0, gnorm 3.23e-06 |
| `parity_py.py` — cùng weights + cùng micro-batch qua 2.1 fp32-eager | loss **11.229424 / 11.229424** (Δ **9.6e-07**), hidden rel **2.566e-07**, **402/402** params dưới 2% (tệ nhất `head.weight` **1.0e-05**), gnorm rel **3.2e-07** → **PASS** |
| `dpcheck.py` — `world=2` có tái tạo đúng `world=1`? (cùng seed, hai slice phẳng của hai rank ghép lại thành vector đầy đủ) | 3060: grads max\|Δ\| **1,788e-07** với **sàn nhiễu run-to-run đo được là 2,384e-07** (limit 4× = 1,000e-06), weights **1,364e-12** → **xanh**. Trên **2× T4** (mỗi rank một card): grads **2,384e-07 = đúng sàn nhiễu**, weights **1,364e-12** → **xanh**. Vì thế cửa là *bốn lần sàn nhiễu*, không phải một epsilon tự chọn: bản đầu dùng `1e-6` cố định và báo FAIL ở 7,3e-04 *rel* cho tới khi một thí nghiệm đối chứng (`world=1` vs `world=1`) lộ ra rằng đó là **thứ tự giảm của cuBLAS giữa hai process**, không phải bug DP. Hai sửa đổi từ cổng Muon bên dưới: sàn giờ là **element-wise max của cả hai đường** (`--noise` *và* `--dp2`, vì đường DP đổi thứ tự atomic của riêng nó — đo sàn riêng trên `world=1` là quá lạc quan cho đường DP), và cửa cũng là **element-wise** chứ không phải max cả vector — một phần tử nhiễu ở chỗ khác từng cho phép một lỗi lớn ở chỗ này |
| smoke 300 step trên corpus thật | loss **11.2294 → 1.2954** (ema 1.2847), gnorm 378 → 0.86, kt/s trung bình **3.82** (3.71–3.85), vram **5.07 GB** / peak 4.77, cache hit **100%** (`buf 6712 hit 6712`), không NaN |
| **parity xuyên phần cứng** — cùng blob, cùng seed, chạy trên T4 và 3060 (`accum=3`, 6144 tok/step) | bước 10: **3.6275 / 3.6275**, bước 20: **3.1148 / 3.1149**; bước 200: **1.3045 (T4) / 1.2954 (3060)**, cùng vram 5,05/5,07 GB, cùng peak 4.77 GB, cùng `buf 10068 hit 10068` |
| `muon_check.py` — NS của engine == `zeropower_via_newtonschulz5` của reference, **từng phần tử**, trên grad + buffer thật của bước 2 | lệch tuyệt đối xấu nhất **7,749e-07** trên 24/24 ma trận (cửa `1e-4`), tính cả đường transpose `[4D,D]`; phổ kỳ dị trong dải có hạng **p10 0,694…0,715 · median 0,83…0,96 · max 1,202** trong khi gradient vào có điều kiện tới 98 → NS làm phẳng thật, chứ không chỉ "trùng công thức". Xanh cho cả 5 biến thể knob |
| `muon_resume.py` — vòng đời `.mub` + vị trí dữ liệu | ghi 28.312.492 B / 24 buffer (`ver=2 world=1 rank=0`), đọc lại **24/24**, và buffer mà **bước resume đầu tiên đang dùng khớp từng bit với payload `.mub`** (đọc ra bằng `muoncheck=1`; xoá `.mub` ⇒ cùng dump là **24/24 số 0**). Hai resume giống nhau lệch **2,4–3,8e-04** = sàn nhiễu fp32 giữa hai process; có/không buffer lệch **2,7–3,1e-03 = 7–13× sàn**; cặp weights/buffer lệch step bị **từ chối, rc=2**; `steps=5`+resume `steps=15` so với chạy một mạch `steps=20` lệch **2,8–4,8e-04 = 0,7–2,0× sàn** (trước bản vá data-position: ~50 %), và trên corpus thật (`SOW_DATA=…`) cùng phép so là **2,01e-07**. Ba khoảng đó là ba lần chạy gate liên tiếp — chính vì sàn nhiễu là *đo được* nên cửa không phải một epsilon cố định. **Cập nhật 06/11:** một mẫu sàn đơn lẽ từng làm gate FAIL trong `make test` rồi PASS trên đúng binary đó (năm mẫu đơn: `7,5e-05 / 1,2e-04 / 1,7e-04 / 1,9e-04 / 2,9e-04` — trải **3,8×** — còn `worst_s` chỉ `1,3e-04…3,0e-04`, nên tỷ số dao động `0,8×…4,1×` ngay quanh bar `4×`). Sàn giờ là **max của ba cặp** resume-giống-hệt (ba mẫu in hết), `[stream]` vẫn giữ nguyên bar `4×` (bản sửa đúng nằm ở **mẫu số**, không phải ở trần: nới trần thành `max(1e-2, 12×)` từng được thử và chính mutant "đọc `.mub` rồi bỏ" vượt qua nó — `[stream] 8,0×` ăn trọn trong cửa tuyệt đối 1e-2), `[effect]` bar `2×`; mutant "đọc `.mub` rồi bỏ" vẫn fail **cả ba** (`[bytes] 0/24`, `[effect] 0,5×`, `[stream] 8,0×`) — chi tiết ở PLAN 12.6, bài học gate #5 |
| `int8_master.py [stream]` — grad stream 2b-i | bốn refusal `rc=2` đúng từng điều kiện reachable; `buf` giảm **đúng `6L`** mỗi step (`839 -> 815` ở L=4) và **không đổi theo `gs_rows`** (512 hàng = một lát, vẫn 815); một bước **lr=0 đi qua lát trả về checkpoint byte-identical** (encode là phép chiếu, nên cánh này miễn nhiễm butterfly — cánh duy nhất exact trên số học lát trong một run thật); gnorm **454,100 → 454,100** (bar `2e-4` rel, sàn run-to-run `2e-6`, mutant bỏ fold `k_gsq` lệch `8e-4` = bị bắt); moved-code rate **in ra để đọc, không xét**: hai run giống flags đã lệch `3-4 %` code vì `atomicAdd`, nên mọi threshold mà cặp same-flag straddle được là đồng xu |
| `gradcheck [gstream]` — số học lát, dữ liệu cố định | encode/decode row-range **byte-exact** so với gọi cả ma trận, cả hai chế độ dither (dither hash theo index **tuyệt đối** — index cục bộ vỡ ngay ở `sr=1`: mutant 798 code); slice-GEMM với `lda` override bằng đúng các dòng của full GEMM, single-slice **bit-identical**; và `[gstream-bwd]` soi chính call-site `bwd_tern` (lát-vs-materialised trên cùng cotangent seeded). Cánh call-site là bắt buộc, không phải thừa: mutant **bỏ `lda`** sống mọi arm API (`[gstream-rows]/[gemm]` tự gọi `linalg::gemm` chuẩn), chết ở `[gstream-bwd]` với 6 140/6 144 phần tử, worst `9,45e+04×` bound |
| `adafactor.py` — P3 item 3: state factored `(rows+cols)·4` B có đúng quy tắc ngưỡng 128, có resume đúng, và có **giá bằng nhau ở ba chỗ** | `[file]` `.afd` = **880.739 B file / 876.544 B payload** = engine nói = `memmodel.adafactor_bytes(2,256,1024)` = `--plan` in `s` = **0,3804 B/param** (cửa 0,5 %; quy tắc ba bản copy, vì lệch giữa chúng là thứ duy nhất làm rung S3/S4 nói sai), header `world=1 rank=0 cnt=72 adaf_step=5`. `[rule]` **72/72** mục khớp `ADAF_MIN_FACTOR_DIM=128` trên **cả hai chiều**, **14** mục mà `(rows+cols)` thật sự rẻ hơn, và shape này trả **876.544 B thay vì 9.218.048 B** nếu không factor (**−8.341.504 B** — đúng cái-term mà cột `s` của thang bậc được dựng từ). `[resume]` **72/72** restored, `adaf_step=5` nối đúng; split-vs-một-mạch **2,20e-07 = 0,6× sàn**; **sàn đo lại từng run** nên tỷ số dao động (lần chạy lẻ 07/11: 1,2× và 716.643×); thiếu `.afd` ⇒ **1,40e-01 = 400.939× sàn** — tức file được **đọc**, không chỉ được viết; `.afd` lệch step so với checkpoint ⇒ **rc=2** (`inconsistent pair`). `[refuse]` ba cánh: `grad_stream=1+opt=adafactor`, `int8_master=1+world>1` (chết **trước fork**), và `--plan` thì **định giá** chứ không từ chối. `[smoke]` `7,0378 → 0,4608` sau 60 bước int8+dither+factored, không NaN, 10-step mean **6,5348 → 0,5530**. **16 checks, 0 fail — ADAFACTOR ALL GREEN** |

| `phases.py` — bảng phân tách bước `phases=1` có đáng tin không | shape nhỏ, world=2 + world=1: **accounted 100 %** ms/bước trên CẢ HAI rank (cửa ≥ 90), **số barrier mỗi step của hai rank bằng nhau** (lệch ⇒ deadlock 300 s, không phải chi phí), `reduce`+`gather` = 30,9 ms/step ở world=2 và **0,0** ở world=1 (cái bracket ngồi đúng chỗ code), và cái giá của chính thiết bị đo — ms/step bật/tắt lệch **−0,5…+1,1 %** qua ba lần chạy gate, tức nằm
trọn trong dao động run-to-run của cùng binary cùng seed (±0,4 %); ở shape thật là `2036` vs `2041 ms`.
Cửa là **|Δ| ≤ 5 %** một phía, không phải "probe không bao giờ được nhanh hơn" — bản đầu đặt cửa theo
dấu và FAIL ngay ở lần kế tiếp vì nhiễu. **`[h2d]`** (thêm cùng `pin_h2d`): `pin_h2d=0` vs `pin_h2d=1`
so bằng `dpcheck` trên đúng shape nhỏ đó, sàn lấy từ **hai lần chạy của đường chặn** — grads
**1,043e-07** (sàn **1,192e-07**), weights **2,957e-08** (sàn **1,828e-08**, tức **1,6× sàn** trong cửa 4×)
⇒ ring pinned không đổi một bit nào của quỹ đạo; cửa này bắt đúng lỗi mà nó được viết ra để bắt (slot bị
refill trước khi copy của chính nó chạy = kernel đọc ids của micro-batch trước). **PASS ~30 s** |
| `muon_dp.py` — `opt=muon` trên `world=2`: điểm cắt phải né ma trận, sở hữu theo cả ma trận, `.mub.r{0,1}` | shape 742.656 param / 12 ma trận (53 %). `[align/adamw]`: `whole` rỗng ⇒ **không** dịch cắt (`own=[0,371328)` đúng `n/2`), dpcheck vẫn xanh. `[align/muon]`: cắt dịch **-22.656** phần tử ⇒ `own=[0,348672)`/`peer=[348672,742656)`, dpcheck **vẫn** xanh (grads **1,79e-07** = đúng sàn, weights **6,0e-08** vs sàn **6,3e-08**, ở `steps=2`), `.mub.r0`+`.mub.r1` = **10+2** slice **rời nhau** và hợp lại **đúng bằng** 12 tên của file `world=1`. `[cut]`: `zero_cut=ns` ⇒ cắt tại **239.488** (midpoint 371.328, dịch **-131.840**), rank 0 chạy **6/12** ma trận cho **50,0 %** chi phí NS và dpcheck **vẫn** xanh; `zero_cut=239487` (lọt vào trong ma trận) bị dịch ngược ra ⇒ `own=[0,239488)`; `ns` dưới `opt=adamw` ⇒ **rc=2**. `[bytes]`: bước resume đầu tiên **12/12 khớp từng bit** với seed (rank 0 10/10, rank 1 2/2), dời seed đi ⇒ **12/12 số 0**. `[stream]`: checkpoint `world=1` → run `world=2`, worst **3,9–6,8e-03 = 0,8–1,1×** sàn trong-đường **3,5–5,9e-03**. `[guard]`: rank 1 giao file cho rank 0, `world=1` giao file `world=2`, và resume chỉ có **một nửa** cặp `.mub.rN` — cả ba **từ chối rc=2**. **PASS, ~9 s** |
| `vocab_map.py` — **cổng 13**: engine đọc `vocab_map.npz` của 2.1 có **đúng từng phần tử** không, id vào model có đúng không, và resume có từ chối **sai** map không | `[parse]` FNV trên **toàn bộ 65536** phần tử của `fwd` và toàn bộ `inv`, so với numpy — trên map deployed (`sha1 3d817e1edcb3`, `compact 65536 → 221`) **và** bốn map synthetic ép từng nhánh format (dynamic multi-block/incompressible, ZIP stored, long-match, `prefix`); một byte lật phải bị **từ chối**, không được giải tiếp. `[remap]` `x` và `y` **giống nhau từng byte** với corpus đã được numpy renumber sẵn (1024 id + 1024 target), grads của hai đường trong **2,3e-05 … 7,6e-05** (bốn lần gate, tệ nhất **7,61e-05**) trong `atol 1e-6 / rtol 2e-3`. `[scan]` engine **không**-map vẫn từ chối đúng file đó (`733707 of 1048704` — `1<<20` token tuần tự + 128 probe — `largest seen 41693`) và engine **có**-map cho đi qua. `[auto]` tìm đúng một chỗ, và khi không thấy thì in ra chỗ nó đã nhìn. `[guard]` **bảy** case `rc=2` (sha1 khác · ckpt không record mà map đang bật · record mà không bật map · map giải mã hỏng · corpus không phải cái map build từ đó · `vocab_size` cầm tay xung đột · path không tồn tại) + "cùng map" pass + "`none` không áp gì". `[v221]` 10 bước **thật** ở shape deploy: `90760704 params`, `nan=0/399`, loss **5,4489 → 1,8949** (dải bốn lần gate: đầu **5,4461 … 5,4489**, cuối **1,8949 … 1,9312**), `max/median` trong họ `ffn.value.weight` **1,19** (bệnh cũ là một block to **~200×** các block khác). **36 checks / 0 fail, PASS ~20 s.** Loss bước 1 **không** được chấm, và bốn lần gate là lý do: same-path **9,4e-04 / 9,7e-04 / 3,1e-03 / 3,3e-03** trong khi cross-path **5,2e-04 / 5,5e-04 / 2,5e-03 / 4,2e-03** — hai dải lồng nhau hoàn toàn và dấu đảo nhau giữa các lần, tức không ngưỡng nào phân biệt nổi hai đường — xem §D, log [`runs/local-vocabmap-3060.log`](runs/local-vocabmap-3060.log) |
| `lr_schedule.py` — lịch LR có đếm theo **bước global**, và một cosine bị cắt có tự nói ra không | `[global]`: `warmup_steps=6` ⇒ ramp phủ 6 × 192 = **1152 token**; bước 3 lr **2,040e-04** (đúng 1/3 ramp), bước 7 **6,000e-04** = `lr_init`, bước 12 vẫn giữ `lr_init` vì `exit_tokens=0`. Dưới quy ước micro-batch thì 384 token *đã* là đích cuối của ramp ⇒ hai quy ước chênh đúng **`accum*world` = 6×**, và cổng này chọn quy ước nào. `[noexit]` ⇒ dòng đầu là `[lr] exit_tokens=0`. `[full]` (`exit_tokens` = đúng 2304 token run ăn) ⇒ `[lr] cosine completes here`, lr bước cuối **6,000e-05** = `lr_final`, và `lr[12] < 0,2 × lr_init`. `[cut]` (`exit_tokens=4608`, tức 45 % đường) ⇒ **phải SHOUT**: `!! this process ends at 45% of its cosine ... pass exit_tokens=2304;` (cửa 35–60 %, con số gợi ý phải đúng bằng `own`), đồng thời `lr[12] > 3 × lr_final` — bằng chứng rằng điểm đọc từ một run cắt đuôi là điểm của run **chưa anneal**. `[prefix]` (`warmup_steps=267`, run 12 bước) ⇒ nhánh `prefix`, **không** có `!!`: các leg 40 bước không cắt cosine nào cả, chỉ in lr chưa phải `lr_init`. `[rampbound]` (`exit_tokens=1000` < warmup 51.264 token — đúng hình mà lệnh `dp1` trong README từng dùng) ⇒ nhánh **riêng**: `!! exit_tokens=1000 sits at or before the end of the warmup ... anneals nothing`, và lr của nó **khớp từng hàng** với nhánh `prefix` (đúng là ramp trần, không phải cosine đã chạy). `[split]`: 6 bước + resume 6 bước so với 12 bước một mạch — **mọi lr khớp từng hàng, drift < 1e-3 × `lr_init`**, nên bản vá không dựng hai lịch khác nhau cho "cắt giữa đường" và "chạy một mạch". **PASS ~8 s** |
| `dp_overlap.py` — exchange bucketed `overlap=1` có đổi **lịch** của bản copy mà không đổi số học, và không treo | `[agree]` `world=1` vs `world=2 overlap=1`: grads **1,192e-07** = đúng sàn, weights **5,960e-08** = đúng sàn. `[mode]` `overlap=0` vs `overlap=1`: grads **8,941e-08** (sàn **1,490e-07**), weights **5,960e-08**. `[curve]` 12 bước, bốn cặp (pipeline / deep-ring / accum=3 / `grad_ckpt=0`, mỗi cái với twin không-pipeline của nó) so với **sàn trong-chế-độ 2,04e-03**: **1,7× / 2,8× / 0,1× / 0,5×**. `[early]` cấu trúc: `ring=2` → 2–3/11 window rời sớm, `ring=12` → **11/11 ở cả 12 step**, và `overlap=0` **không in dòng counter nào** (hook không bật = lockstep thật). Estimator của mệnh đề "mọi step rời hết" là **best-of-3** (06/11): một sample 12 bước là phép đếm *timing*, contention chỉ có thể đẩy window **qua** release point chứ không ngược lại, nên arm chỉ được repeat (tối đa 3) khi sample đầu hụt; đo trên máy này: lẻ **3/3** và ngay sau `phases.py` **2/2** đạt 12/12, còn trong `make test` thì **11/12** (một step, một window). Mutant `ring=2` fail **0/12 cả ba sample** trong khi `[curve]` vẫn 0,7× floor ⇒ best-of-3 là estimator, không phải lời biện hộ (PLAN 12.6 bài học gate #4). `[live]` mọi nhánh có hard timeout; chạy xong không còn `sow_train`, không còn `/dev/shm/sow22-*`; gate sweep region mồ côi ngay lúc mở. **PASS** (log: [`runs/local-dp-overlap-3060.log`](runs/local-dp-overlap-3060.log)) |
| `dp_teardown.py` — một rank chết thì CẢ HAI dừng, không để lại GPU busy + `/dev/shm` mồ côi | `.swod` của **rank 0** hỏng ⇒ cả hai chết trong **0,57 s** rc=2; của **rank 1** ⇒ **0,45 s**; **`kill -9`** rank 1 giữa chừng ⇒ rank 0 dừng trong **0,26 s** (cờ `alive` bất lực ở nhánh này — chỉ `/proc` thấy); resume **lành** vẫn tới step 12 tuyệt đối, `/dev/shm` sạch, `/proc` không còn `sow_train`. Cửa là **< 30 s**, tức một phần mười `barrier` timeout 300 s mà code cũ đợi thật — con số phải so với 300, không so với 0,45 s của nhánh lành. **PASS, ~3 s** |

Chữ số sau dấu phẩy thứ 6 xê dịch giữa các lần chạy vì tổng ||g||² qua `atomicAdd` — cửa của các
cổng là *tolerance* chứ không phải chữ số, nên điều đó không ảnh hưởng kết luận.

**Ba cổng T4 chạy lại bằng binary ĐÃ VÁ LR** (`runs/kaggle-muon-anneal-t4.log`, 31/10): gradcheck
**ALL GREEN**, ckpt_equiv **PASS** (worst rel gnorm **6,605e-06** trên 138 params, worst rel loss
0,000e+00), dpcheck **ba cặp ok** — adamw midpoint grads **2,366e-07** với sàn run-to-run 1,974e-07,
adamw `overlap=1` 3,576e-07, Muon `ns` **1,490e-07** với sàn 1,192e-07, weights 9,095e-13 / 1,364e-12.
Một chi tiết chỉ lộ ra khi đọc log của bản vá: mọi arm dpcheck in `[lr] exit_tokens=0 ... warmup of 267
steps x 64|128 tokens`, tức hai nhánh `world=1`/`world=2` giờ có `tok_step` **khác nhau** (64 vs 128) —
nhưng lr bước 1 của chúng vẫn bằng nhau từng chữ số (**6,00e-06**) vì ramp của `lr_at()` có **sàn 1 %**
tại `tokens_seen=0` (`lr*(0.01 + 0.99*tokens_seen/wt)`), nên cổng `dpcheck` không bị lịch LR nhiễm. Trên
máy này `make test` chạy lại trọn 12 cổng sau phiên đó: **RC=0, build 0 warning**. Sau bản vá
`vocab_map`, `make test` có **13** cổng và chạy lại trọn bộ trên máy này: **RC=0, 0 warning**, cổng 13
**36 checks / 0 fail** — bốn lần chạy đều vậy, nguyên văn ở [`runs/local-vocabmap-3060.log`](runs/local-vocabmap-3060.log).
Cổng 13 là cổng thứ **tư** có leg trong kernel Kaggle (`3c`, mặc định bật) và từng **chưa in một kết quả
nào trên card thật**: `make all` không build `build/vocab_check`, nên mọi kernel từ trước tới nay đi qua
leg đó in đúng một dòng "missing" rồi skip — một cổng mặc định bật mà không ai build binary của nó thì
không phải cổng xanh, nó là cổng không chạy. Đã sửa ở leg 1, và lần nộp thật đầu tiên
`vutuong123/sow-math-22-v221-qual-t4` (03/11) in **36 checks / 0 failed — PASS ngay trên T4**, với
`[remap:grads] worst rel diff 1.21e-07` — sạch hơn hẳn 7,61e-05 tệ nhất của bốn lần gate trên 3060. Diễn tập cũng được nâng lên đúng hình đó: chạy
trong **tree đã giải từ blob** (`SOW22_WORK`) với corpus mà phiên sẽ thật sự dùng, thay vì từ `2.1/` trực
tiếp — **36/36, rc=0**, và chính cách diễn tập này bắt được một giả định sai của `[auto]`: nhánh "map
không tồn tại" trước đây dựa vào việc *không có* `vocab_map.npz` bên cạnh corpus, mà corpus kéo từ Hub về
thì repo `tritueviet/sow-math` **có** shipped một file cạnh nó ⇒ một FAIL không có thật. Giờ nhánh đó tự
dựng chỗ trống (một symlink trong thư mục rỗng) thay vì thừa kế môi trường.

Parity chạy bằng weights *dump từ 2.2* nên không phụ thuộc init; muốn tự tay đối chiếu thì
`tests/probe_ffn_value.py` so từng tensor một của một block.

## Checkpoint format v2 (`SOWC`)

```
"SOWC" | i32 ver=2 | i64 step | i64 tokens | i32 cfg[8] | i32 count
  { name(len,i32) | ndim(i32) | dims(i64[]) | f32 data } * count
| i32 has_opt | i64 adam_t | i32 opt_count | { m[], v[] } * opt_count
```

`cfg[8]` = `n_layer, n_embd, head_size, vocab_size, ctx_len, chunk_len, ffn_ratio, bitnet`
(ví dụ dump: `(12,768,64,65536,512,16,4,1)`). `load_checkpoint` **từ chối** nếu cfg lệch.
Ghi nguyên tử: `tmp` + rename, và bản cũ được xoay sang `ckpt_prev.pt`. `ckpt_last.pt` có AdamW
(`m,v,t`) nên resume không mất bước warmup; `sow-final.pt` chỉ có weights.

Hai thứ *không nằm trong* `SOWC` mà resume vẫn cần:

* **`<checkpoint>.mub`** (`SMUB`) — một buffer momentum fp32 cho mỗi ma trận Muon, ghi cạnh file
  weights cùng step. Format weights phải giữ nguyên để `sowc2pt.py` và evaluator 2.1 còn đọc được,
  nên state của Muon đi file riêng. `load_state` so `step` trong header với `step` của `SOWC` và
  **từ chối cặp lệch** (rc=2) — đó là dấu vết của một lần bị kill giữa lúc ghi.

  ```
  "SMUB" | i32 ver=2 | i64 muon_t | i64 step | i64 tokens | i32 cnt | i32 world | i32 rank
    { i32 name_len | name | i64 numel | f32[numel] } * cnt
  ```

  `ver=1` ra đời trước `world=2` và **không có cặp world/rank**, nên payload bắt đầu sớm hơn 8 byte —
  đúng cái kiểu khác biệt mà một parser thứ hai viết tay sẽ đọc nhầm (`world` thành name length, rồi
  một `numel` 8 byte giữa mảng float). Vì thế cả hai test dùng **một decoder duy nhất**,
  `tests/smub.py`, và nó đi hết file rồi đòi `offset == filesize`.
  Dưới `world=2` file mang tên theo rank — `ckpt_last.pt.mub.r0` + `.r1`, mỗi file chỉ chứa ma trận
  của rank đó — và `load_state` từ chối nếu `world`/`rank` lệch. Một file `ver=2 world=1` vẫn là
  **whole-model** và được phép nạp vào run `world=2`: mỗi rank lấy phần ma trận của mình,
  `[resume] rank %d: muon buffers %d/%d … (whole-model file: the rest belongs to the peer)`; nếu
  `world=2` mà chỉ có `.mub` (không có `.mub.rN`) thì driver in `seeding both ranks from …` rồi dùng
  nó, vì đó chính là tình huống "pre-train một card, scale lên hai". Ngược lại, thiếu **một nửa** cặp
  (`.mub.r1` có mà `.mub.r0` không — save chết giữa hai lần rename) là **rc=2**: một rank mang history
  trong khi rank kia chạy momentum số 0 không phải "khởi động lại", mà là hai đường cập nhật khác nhau
  cùng đi tiếp.
* **Vị trí dữ liệu** — không lưu ở đâu cả, mà **tính lại**: `Dataset::advance(step0·accum)` rút đúng
  dãy offset mà process trước đã rút, nên một resume đọc tiếp corpus chứ không đánh lại đoạn cũ
  (`train.cu` in `[data] sampler walked N windows forward`). Run fresh `step0=0` → không rút gì.

Dưới `world=2`, `SOWC` **mất hẳn section optimizer** (`has_opt=0`) vì mỗi rank chỉ giữ một nửa state —
ghi cả hai nửa chồng lên nhau sẽ là file 1,42 GB *đầy rác*. Thay vào đó là side-car `SWOD` cho từng
rank, `ckpt_last.pt.r<rank>.swod`:

```
"SWOD" | i32 ver=1 | i32 world | i32 rank | i64 adam_t | i64 step | i64 tokens | i32 count
  { name(len,i32) | i64 off | i64 len | f32 m[len] | f32 v[len] } * count
```

`load_shard` từ chối nếu `world`/`rank` lệch, và `train.cu` abort nếu `step` của shard khác `step`
của `SOWC` — hai file này chỉ có nghĩa **theo cặp cùng rank**. Read path của `SOWC` vẫn nhận cả
checkpoint world=1 (section `m,v` nguyên tensor) rồi cắt ra slice của rank, nên một model 2.1 hoặc một
run `world=1` cũ vẫn là điểm khởi đầu hợp lệ cho `world=2`.

Chấm điểm bằng harness 2.1 (convert là hop format, không phải bước train):

```sh
python3 tools/sowc2pt.py out/ckpt_last.pt out/sow-2.2.pth       # --opt để kèm state
CUDA_VISIBLE_DEVICES=1 python3 ../../2.1/sow-math/sow_math_eval.py \
  --weights out/sow-2.2.pth --test ../../2.1/sow-math/eval_data/ADD_base_test.jsonl \
  --limit 500 --bitnet
```

Mốc tham chiếu của 2.1 (cùng corpus, cùng shape, 1 epoch, 2× T4): exact-match **118/500 = 23.6%**,
và **100%** trên operand trong ±999. Một run 2.2 không lại gần con số đó thì chưa phải port đúng.

## Khác

* **Init**: `orthogonal_()` của torch chạy Householder QR, O(rows·cols²) — với head `[65536,768]` là
  ~4e10 flop thuần C++ nên **không làm**. Thay bằng mẫu đúng phân phối của nó:
  `w ~ N(0, gain/sqrt(max(m,n)))`, cột có `E‖col‖² = gain²` và gần không tương quan
  (xem comment `src/model.cu:34-42`). Chỉ ảnh hưởng run tự seed, không ảnh hưởng parity.
* **Ternary**: 2.2 **lượng tử hoá lại mỗi lần đi qua** ma trận (`scale = mean|w|`,
  `code = clamp(round(w/scale),−1,1)`, STE), nên với `grad_ckpt=1` cost là 2×/block. 2.1 có
  `cache_codes=True` giữ code trong một step — một điểm có thể lấy lại ~một phần chi phí checkpoint.
* **Recurrence**: kernel template `<N=64, CHUNK=16>`; `head_size=64` là giá trị duy nhất được compile,
  `train.cu` chặn `chunk_len != 16` ngay khi parse.
* **Không có**: NCCL, CPU-offload, bf16/fp16 compute path, CUDA graph. **Có từ 10/2026**: multi-stream
  (một stream copy `g_cs` cho exchange) và **overlap** (`overlap=1 ring= win_mb=` — window gradient rời
  đi trên điểm release của backward, xem mục *Exchange overlap*). `world=1`: một device, một rank, fp32,
  eager. `world=2`: hai process trên hai device, vẫn fp32 eager; số lần chờ barrier mỗi step là **1** thay
  vì ~93 — counter cộng dồn thay barrier theo window ở **cả hai mode** (`overlap=0` vẫn đi qua cùng đường
  đó và log ra `ring=1, the same counters`), nên `barrier` của bốn nhánh T4 chỉ 0,0–3,6 ms/bước; còn
  **1,85× một rank** là số đo được trên 2× T4 (`runs/kaggle-overlap-t4.log`).

## Tracking — bốn việc đã đóng; bốn con số T4 đã về, và cái cuối là **chất lượng ở run dài**

Thứ tự dưới đây là thứ tự làm: (A) rẻ nhất và kiểm chứng được **hoàn toàn trên máy dev** — đã xong,
(B) cần sửa layout sở hữu — đã xong, xanh bằng cổng riêng `tests/muon_dp.py`, (C) cần số đo trên đúng
cặp T4 nên phải instrument trước khi đốt quota — **số đó đã có**, và nó đổi luôn tên của việc còn mở:
không phải "exchange chậm" mà là "`data` làm card ngồi không". Cái tên mới đó cũng đã đóng:
`data_warm=1` mua lại **+40 %** trên đúng cặp card. Thuật toán còn lại của C — bucketed exchange
overlap — **đã dựng xong và đã xanh cổng riêng** (`tests/dp_overlap.py`, `overlap=1`), nên phần mở của
C thu lại còn đúng HAI con số mà chỉ T4 cho được: **`w1`** (một rank, cùng shape — nghiệm thu của C
đang thiếu nó) và **độ sâu ring đáng dùng**. Cả hai nằm trong MỘT knob (`--set ovl=1`), run
`tritueviet/sow-math-22-overlap-t4` (28/10) đã trả lời: **`w1` = 2.963,2 ms/bước · 2,07 kt/s ⇒ hai
rank 3,84 kt/s = 1,85× — nghiệm thu ĐẠT**, và **độ sâu ring là knob sai** (ngân sách staging bị chia
cho ring nên tỉ lệ window rời sớm ≈ 1/23 bất biến). Câu hỏi mở mới: nhánh `23@16` trên T4. **Cái cuối
cùng của chuỗi đó là chất lượng**: `runs/kaggle-muon-qual-t4.log` (31/10) chạy `world=2 opt=muon
zero_cut=ns` trọn 8.800 bước = **108,13 M token** trong **7,96 h** trên cặp card thứ bảy và chấm
**`--bitnet` 116/500 = 23,20 %, in-range 116/118 = 98,31 %** — tức 2.2 chạm mốc 118/500 của 2.1 với
**74 %** số token của mốc đó, nhưng đồng thời để lại **ba ô mở mới**, cả ba đều là câu hỏi *phiên chạy*
chứ không phải câu hỏi code: **(i)** A/B *thật* của optimizer — phiên này đổi hai biến cùng lúc
(`muon` + `world=2` = global batch 12.288 token) nên "Muon thắng AdamW ở cùng token cùng batch" vẫn
chưa có số, và nó cần `world=2 opt=adamw` ở đúng 108,13 M token. **Ô này đã có số, và số đó lật
hướng trả lời**: `runs/kaggle-adamw-ab-t4.log` (31/10) chạy `world=2 opt=adamw` trên **đúng** shape
deploy 191,08 M + corpus `math_add8m.bin` + seed 42 + global batch 12.288 token/bước +
`exit_tokens=144.953.856` của nhánh Muon, chỉ đổi optimizer — **8.000 bước = 98.304.000 token**
trong **7,18 h** trên cặp card `a93af4fe`/`b23be083`, chấm cùng phiên: **`--bitnet` 13/500 = 2,60 %,
in-range 13/118 = 11,02 %, ngoài dải 0/382** ở lr cuối **1,920e-04 = 3,20× lr_final** (đúng cái cảnh
báo `[lr] !! this process ends at 67% of its cosine` mà bản vá in ra thay vì làm thinh), trong khi
Muon ở cùng tầm token (108,13 M) là **116/500** ⇒ khoảng cách **10×**, và nó không phải việc chỉnh
lịch. Census chỉ thêm một manh mối về *vì sao*: phổ `blocks.0.att.key` của AdamW **dày**
(`-1=24,2 % / 0=51,5 % / +1=24,2 %`, khớp run AdamW `world=1` 54 M) còn của Muon anneal **thưa**
(`-1=7,8 % / 0=84,4 % / +1=7,8 %`) — hai optimizer học hai cấu trúc lượng tử hoá khác nhau chứ không
chỉ nhanh chậm khác nhau. Nửa **paired** của câu hỏi — AdamW có chạm **118/500** khi cosine chạy
trọn tới **144.961.536 token** như Muon không — **đã có số**: phiên nối
`sow-math-22-adamw-anneal-t4` (leg `resume_leg=1`, `resume_steps=0` ⇒ harness tự tính 3.797 bước,
nối đúng `ckpt_last.pt` + `.r{0,1}.swod` mà phiên 8.000 bước vừa ghi ra, **3,46 h**, cosine khép ở
`lr_final` 6,000e-05) về với **`--bitnet` 15/500 = 3,00 %**, in-range **15/118 = 12,71 %** — tức
đuôi lạnh chỉ mua thêm **+2/500** (13 → 15) trong khi Muon ở **đúng** mức token, shape, global batch
và seed đó là **118/500 = 23,60 %**, in-range **118/118 = 100 %** ⇒ chênh **7,9×** là của **optimizer**,
không phải của lịch; xem [`runs/kaggle-adamw-anneal-t4.log`](runs/kaggle-adamw-anneal-t4.log).
Một chiều đo được nhân tiện của cùng phiên đó: AdamW **rẻ hơn về giờ** — **3,983 kt/s**
(+2,9 % so với 3,871 của nhánh Muon) và `xchg` gather **80 ms** thay vì 337 (không có Muon buffer để gom), còn census thì
vẫn **dày** (`-1=23,3 % / 0=53,4 % / +1=23,3 %`) sau anneal ⇒ cấu trúc lượng tử hoá khác nhau là của
đường học, không của nhiệt độ đuôi LR; **(ii)** lịch LR — `exit_tokens` để
mặc định khiến cosine mới đi ~75 % đường (lr cuối 1,42e-04 thay vì 6e-05), nên 116/500 là điểm lấy với
đuôi nóng. Ô này **đã đóng cả hai nửa**: nửa code là nguyên nhân (`lr_at()` nhận micro-batch thay vì bước global
(warmup bò xong sớm `accum*world` lần) **và** một đích không với tới bị cắt trong im lặng — bản vá + dòng
`[lr]` + cổng `lr_schedule.py` ở §Test), nửa đo là `runs/kaggle-muon-anneal-t4.log` (leg `resume_leg=1`,
nối cùng checkpoint tới **144.961.536 token** để cosine chạm `lr_final`, 3.297 bước = **3,31 h trên cặp
T4**): **118/500, in-range 118/118 = 100 %**, hai câu lật lại đúng là hai câu đuôi nóng giữ — và
`runs/kaggle-percase-t4.log` sau đó **đo trực tiếp** điều đó trên per-case json (GAINED đúng hai câu, LOST 0,
ngoài dải +0) thay vì suy ra từ phép trừ tập hợp; **(iii)**
ngoài dải vẫn **0/382** lần thứ tư — chuyện data/recipe, không knob tốc độ nào chạm được.
Việc **D** thì ngược lại: không phải một con số chờ card mà là một thứ **chưa port, và nay đã port**
(`vocab_map.npz` của 2.1), và đóng nó không đổi các số ở trên mà đổi *cách đọc* chúng — xem §D.

### A. Vị trí dữ liệu sống sót qua resume — ✅ đã đóng bằng `Dataset::advance()`

* **Hiện trạng (trước bản vá)**: `Dataset::open()` gọi `rng.seed(seed)` rồi `sample()` rút `off(rng)` cho mỗi batch
  (`src/data.cu`). Một process mới nối tiếp `ckpt_last.pt` sẽ seed lại đúng `seed` và **đánh lại đúng
  dãy window** của đoạn mà nó tiếp quản — hai phiên nối nhau ăn đúng số token ghi trong
  `train_log.csv` nhưng **không** ăn số token mới. Toàn bộ kết luận "một epoch = hai phiên" hiện đứng
  trên giả định resume = đi tiếp, và giả định đó sai.
* **Sửa (đã làm)**: `Dataset::advance(n_calls, B, T)` trong `src/data.h`/`src/data.cu`, `train.cu` gọi
  `ds.advance((int64_t)step0*o.accum, B, T)` ngay trước vòng train và in
  `[data] sampler walked N windows forward (resume at step M)`. **Không** đi theo `rng.discard(k)` như
  kế hoạch đầu ghi: `uniform_int_distribution` có thể ăn *số lần draw biến thiên* cho mỗi giá trị, nên
  discard k lần draw sẽ đặt stream vào một vị trí mà run gốc chưa từng đứng — advance đếm theo **số lần
  gọi `sample()`** (`accum` lần mỗi step; mỗi lần rút `B` offset ở chế độ thật, `B·T` giá trị ở chế độ
  synthetic) mới là "đứng đúng chỗ process cũ đang đứng". Run fresh có `step0 = 0` ⇒ không advance,
  **dãy window y như cũ**, mọi baseline đã ghi ở trên vẫn nguyên. Dưới `world=2` mỗi rank đã có seed
  riêng (`seed + 1000·rank`), và mỗi rank advance trên stream của chính nó.
* **Nghiệm thu** (số của ba lần chạy gate liên tiếp): `steps=5` + resume `steps=15` so với chạy một
  mạch `steps=20` lệch **2,8–3,9e-04 = 0,7–1,6× sàn nhiễu** của *hai resume giống hệt nhau* — tức
  không phân biệt được với "chạy lại cùng một thứ", giới hạn thấp nhất mà fp32 cuBLAS cho phép. Trước
  bản vá, chính phép so đó lệch cỡ **50 %** (3,4 vs 7,0 loss). Đây là check `[stream]` trong
  `tests/muon_resume.py`, và nó là check **cuối cùng** được thêm vào — trước đó nó phải bỏ vì engine
  không có quyền tuyên bố resume = đi tiếp.
* `advance()` có **hai nhánh** và `[stream]` chỉ đi qua nhánh synthetic (mỗi `sample()` rút `B·T` id).
  Nhánh quyết định phép tính epoch trên Kaggle là nhánh *thật*: một offset mỗi row, đọc thẳng từ mmap,
  không modulo. Gate có thêm check `[stream/real]`, tự bật khi trỏ vào một corpus:
  `SOW_DATA=/path/math_add8m.bin python3 tests/muon_resume.py` ⇒ `steps=4` + resume `steps=4` so với
  `steps=8` một mạch lệch **2,01e-07**, và dòng `[data] sampler walked 4 windows forward` phải xuất
  hiện. Không có `SOW_DATA` thì gate in rõ nó đã *bỏ lỡ* nhánh nào, thay vì im lặng báo xanh.
* **Chưa đóng ở A**: `train_log.csv` chỉ ghi `tokens` do rank 0 cộng dồn, nên một resume *sai* `seed`
  (đổi `seed=` khi tiếp tục) sẽ âm thầm đổi luôn dòng dữ liệu mà không lệch khỏi checkpoint nào cả.
  Đó là cửa dùng người, không phải cửa thuật toán; muốn chặn thì `SOWC` phải mang `seed` + `data_path`,
  tức là thêm một field vào format đã có `sowc2pt.py` và evaluator 2.1 đọc.

### B. `opt=muon` trên `world=2` — sở hữu theo ma trận, không theo phần tử — ✅ đóng **cả ba nửa**: `ddp::align_cut()` cho số học, `zero_cut=ns` + `runs/kaggle-muon-dp-t4.log` cho tốc độ, `runs/kaggle-muon-qual-t4.log` cho **chất lượng ở run dài** (`--bitnet` **116/500 = 23,20 %**, in-range **116/118**)

* **Hiện trạng (trước bản vá)**: Newton-Schulz cần *cả* ma trận trong tay một rank, còn ZeRO-1 cắt
  vector phẳng ở phần tử bất kỳ ⇒ `train.cu` từ chối `opt=muon && world>1` (rc=2). Đó là lý do Muon
  chưa góp phần nâng trần 4–7 B.
* **Sửa (đã làm)**: kế hoạch đầu nói "đổi đơn vị shard từ element sang tensor", thực tế chỉ cần
  **dời đúng một điểm cắt** — vì hai rank chia nhau một vector phẳng bằng MỘT ranh giới, và vấn đề
  duy nhất là ranh giới đó rơi vào *trong* một ma trận. `ddp::attach(params, err, whole)` nay nhận
  thêm danh sách tensor phải nguyên vẹn (`muon_takes()` chọn, y hệt tiêu chí Muon dùng để lập danh
  sách); `align_cut()` thấy điểm cắt nằm thắt bên trong một span cấm (không trùng ranh giới nào) thì kéo nó về **ranh giới gần
  nhất** của span đó (hoà → về phía dưới), và vì span của hai tensor phân biệt không chồng nhau nên
  một lượt là đủ. `layout()` công bố `own/peer` đã căn chỉnh thay cho midpoint, `g_want_cap` cấp theo
  phía **to** nhất nên số vòng staging không đổi. `Muon::init()` đi theo checkpoint order đặt
  `it.mine = (lo >= rlo && hi <= rhi)`: của mình thì buffer + scratch + `gsq()`/`apply()`, của peer thì
  **không tồn tại trên card đó** — không alloc, không kernel, không slice trong `.mub`. Scratch cũng
  nhân theo đó: `max_n`/`max_min` chỉ tính trên ma trận của rank mình, nên ma trận to nhất của bạn
  không mua một byte nào. Một tensor bị cắt đôi vẫn là **lỗi init** (rc=2, "Newton-Schulz needs it
  whole") chứ không phải thứ để âm thầm thích nghi: nửa ma trận đã orthogonalised nhìn như một cập
  nhật bình thường và train như nhiễu.
* **Kéo theo**: **`.swod` nguyên si** — nửa AdamW vẫn cắt theo phần tử, chỉ là trên khoảng đã căn
  chỉnh, nên kế hoạch "format .swod phải đổi" là sai. Chỉ `SMUB` đổi: `ver=2` thêm `world`/`rank`,
  tên file thành `.mub.r{0,1}`, và một file **whole-model** (`ver 1` hoặc `ver 2 world=1`) được phép
  nạp vào run `world=2` — mỗi rank lấy phần ma trận của mình, phần còn lại in `[resume] rank N: muon
  buffers X/Y … (whole-model file: the rest belongs to the peer)`. Đường đó chính là tình huống thật:
  pre-train một card rồi scale lên hai trong một phiên Kaggle.
* **Nghiệm thu** — `tests/muon_dp.py` (mục "Ba cổng mới", nay là **sáu nhánh**), **PASS**: `[align/adamw]`
  chứng minh bản vá **bất lực** với đường AdamW (không dòng `cut moved`, `own` đúng `n/2`, dpcheck xanh
  như cũ); `[align/muon]` cắt dịch `-22.656` và dpcheck **vẫn** xanh với Muon; `[align/muon]` sở hữu 10/2
  rời nhau, hợp đúng bằng tập `world=1`; `[cut]` cân NS 6/6 cho **50,0 %** chi phí mà dpcheck **vẫn** xanh,
  và cắt một phần tử lọt vào trong ma trận thì bị `align_cut()` dịch ngược ra ngoài; `[bytes]` **12/12
  khớp từng bit** — không có tolerance nào để cãi; `[stream]` world=1 → world=2 nằm trong band hỗn loạn
  (0,8–1,1× sàn); `[guard]` ba trường hợp sai (nhầm rank, nhầm world, và chỉ có **một nửa** cặp `.mub.rN`)
  bị từ chối rc=2. Điều **không** làm ở đây: chạy `muon_check.py` dưới `world=2` (quỹ đạo NS là
  hàm của *một* ma trận, mà mỗi ma trận giờ do đúng một rank cầm nguyên vẹn — cổng world=1 đã phủ),
  và số đo kt/s trên T4 (còn mở lúc viết dòng đó — nay đã có, bullet cuối của mục này).
* **Rủi ro đã biết — ĐÃ ĐO, vẫn còn**: 402 tensor lệch nhau ~1000× nên chia theo tensor **không tự
  cân bằng**. Trên shape gate, rank 0 nhận **10** ma trận = 262.144 param, rank 1 nhận **2** =
  131.072 (lệch 2:1 về *số* phép NS), và `own/peer` = 348.672/393.984 tức **lệch 6 % về byte trao
  đổi**. Engine không phàn nàn gì (mọi ma trận nguyên vẹn là đủ điều kiện đúng), nhưng hai card cùng
  nhàn hay không là câu hỏi khác — cơ chế *chia lại quyền sở hữu theo chi phí NS* (`min²·max`) lúc đó
  **chưa tồn tại** (có ở bullet dưới), và trên shape thật thì dòng `[opt] Muon: … this rank runs N of
  them` + `[dp] ZeRO-1:` là chỗ phải đọc trước khi tin.
* **Cái rủi ro "không tự cân bằng" hoá ra là chế độ MẶC ĐỊNH, và nó tệ hơn "2:1" nhiều**: đo trên 3060
  với đúng shape deploy (L12 D768 V65536, 191.084.544 param), midpoint rơi ở phần tử 95.542.272 trong
  khi 72 ma trận Muon chỉ chiếm **84.934.656** phần tử — vì `emb.` và `head.` là **đuôi** của checkpoint
  order và Muon **không** lấy chúng, nên toàn bộ danh sách ma trận nằm **dưới** điểm cắt.
  `align_cut()` không bao giờ cháy (không ma trận nào bị cắt đôi), và kết quả là **72/72** ma trận cho
  rank 0: bảng `[phase]` đọc `apply 312 ms gpu` trên rank 0, **17 ms** trên rank 1, tức `world=2`
  không chia sẻ chút Newton-Schulz nào — nó chỉ **đổi chỗ ngồi** của toàn bộ chi phí NS. Dòng
  `[opt] Muon: … this rank runs N of them` in ra đúng sự thật đó, và nó là dòng phải đọc **trước khi**
  tin bất kì số kt/s nào của Muon+DP.
* **Cơ chế chia lại theo chi phí NS — đã có, dưới dạng knob `zero_cut=ns`** (`src/ddp.cu`): duyệt
  **ranh giới ma trận**, chọn boundary cân bằng `min²·max` (độ đo NS: `a²·b` với `a=min`, `b=max`, sau
  bước transposing của `muon.cu`), rồi vẫn đưa kết quả qua `align_cut()`. Ở shape deploy: cắt tại
  **45.207.552**, **36/72** ma trận và **50,0 %** chi phí cho rank 0. Cái giá, và lý do nó là knob chứ
  không phải default: hai nửa giờ lệch **45,2 M vs 145,9 M** nên rank 0 đẩy **145.876.992** phần tử mỗi
  pha thay vì 95.542.272 (23 → **35** window step), tức mua NS bằng đúng thứ §C đã quy kết là pha đắt
  nhất. Midpoint vẫn là mặc định, từng byte; `zero_cut=<k>` cho phép cắt ở một phần tử tuỳ ý (vẫn bị
  `align_cut()` dịch ra khỏi ma trận), và `zero_cut=ns` khi `opt=adamw` bị **từ chối rc=2**
  (`has nothing to balance`) thay vì âm thầm trả về midpoint. Cổng: mục `[cut]` của `tests/muon_dp.py`.
* **Cái giá đó KHÔNG hiện ra bằng thời gian trên card thật — và đó là kết luận đáng đọc nhất của §B**
  (`runs/kaggle-muon-dp-t4.log`, cặp card THỨ NĂM, 723 s, năm nhánh × 40 bước, `overlap=0`, corpus thật):
  - Midpoint lặp lại đúng chẩn đoán trên 3060: `[opt] Muon: … this rank runs 72 of them`, `apply` gpu
    **577,5 ms** ở rank 0 vs **10,8 ms** ở rank 1. Một bước 12.288 token hết **3.674,0 ms** ⇒ `x0m`
    **3,34 kt/s** cạnh sàn một rank `w1m` **1,76 kt/s**.
  - `zero_cut=ns` chia đôi thật: `apply` gpu thành **280,3 / 274,8**, tổng hai rank 555,1 vs 588,3
    (**−5,6 %** — số học được DỜI, không được tạo ra), bước còn **3.391,6 ms** ⇒ **3,63 kt/s**, tức
    **+8,7 %** so với midpoint.
  - Trong lúc số học NS chia đôi, **byte của exchange tăng 1,53×** (364 → **556 MB** mỗi rank mỗi pha,
    23 → **35** window step) mà tổng host `reduce`+`gather` của cả hai rank lại **giảm 23 %**
    (**1.954,6 → 1.496,9 ms**). Lý do: ở `ring=1` hai cột đó đo **cửa sổ chờ**, không đo chép — ở
    midpoint rank 1 cầm **0** ma trận nên 1.251,8 ms "exchange" của nó phần lớn là chờ rank 0 làm xong
    577 ms NS; khi hai card cùng bận, chỗ chờ đó biến thành việc thật. **Chia NS không mua tốc độ bằng
    cách làm exchange nhanh hơn; nó mua bằng cách cho cái card đang ngồi không việc để làm.**
  - Giá của Muon so với AdamW, đo bằng cùng một cái thước trong cùng một phiên: một rank
    **−16,6 %** (1,76 vs 2,11), hai rank với cut cân bằng NS **−7,1 %** (3,63 vs 3,91) ⇒ hai card thu hồi
    ~9,5 trong 16,6 điểm phạt.
  - Hệ số DP trên cặp card thứ năm: `x0a`/`w1a` = 3,91/2,11 = **1,85×** (lặp lại 1,84× của
    `kaggle-dpres-t4` và 1,85× của `kaggle-overlap-t4`, tức con số thuộc về engine chứ không thuộc về
    phần cứng may rủi); `x0m`/`w1m` = **1,90×**; `xns`/`w1m` = **2,06×** — và 2,06× KHÔNG phải DP siêu
    tuyến tính: một rank còn tự trả `norm` 167,9 + `sync` 294,4 = **462,3 ms** mà ZeRO-1 chia đôi (ở
    world=2 hai cột đó là 3,8 và 0,0). Bỏ 462 ms đó đi thì phần "chia NS" còn lại đúng cái +8,7 % trên.
  - Chi phí tuyệt đối của NS trên T4: **587,8 ms** gpu/bước cho 72 ma trận, so 293 ms trên 3060 ⇒
    **~2,0×**, gấp đôi tỉ lệ 0,59× của `kt/s` tổng hợp — vì 15 GEMM fp32 là chỗ T4 (không có bf16) đau
    nhất, còn `kt/s` trộn compute với memory traffic nơi T4 chỉ chậm hơn ~1,2×.
  - VRAM đi theo **quyền sở hữu**, không theo nửa vector: `ns` để rank 0 còn **0,02 GB** Adam state +
    0,16 GB buffer nên **3,85 GB**, rank 1 cầm nốt 103,4 M param nên **4,60 GB** (midpoint đối xứng hơn:
    4,07/4,34); `graph` của rank 0 1,82 → **1,60 GB** vì ma trận to nhất của nó không còn `head.`; và
    `w1m` 4,74 vs `w1a` 5,05 = **−0,31 GB**, đúng cái −0,32 GB mà §Muon đo trên 3060, nay có số T4.
  - **Những gì run này không đóng**: `dpcheck` trên hai card thật chạy theo cut MẶC ĐỊNH, nên
    `zero_cut=ns` vẫn chỉ có bằng chứng số học ở máy dev (cổng `[cut]`) cộng dấu hiệu trong log —
    `x0m` và `xns` ở bước 10 trùng nhau tới chữ số thứ tư (loss 3,8133 / 3,8132, gnorm 34,216 / 34,273);
    40 bước không nói gì về chất lượng, và loss không so được giữa các world vì `lr_at()` lịch theo
    **token** (cùng bước 40: lr 5,27e-04 ở world=2, 2,66e-04 ở world=1). **Cả hai đã đóng bằng
    `runs/kaggle-h2dpin-t4.log`** (31/10, MỘT nộp bốn leg, corpus thật cho cả 3c/5d/5e/5f): leg 3c thêm
    cặp Muon riêng (`dp_mref`/`dp_mrefb` ở `world=1` đối chứng *cùng optimizer*, `dp_mns`/`dp_mnsb` ở
    `world=2 zero_cut=ns`, `--noise --dp2`) — trên hai card thật grads **1,788e-07** trong sàn
    **2,980e-07**, weights **2,274e-10 = đúng sàn** ⇒ `world=2 matches world=1` (diễn tập trên một card
    hôm 30/10: 1,490e-07 trong sàn 2,384e-07, weights 2,474e-10 trong 2,310e-10). Leg 5e thêm nhánh
    **`xno`** (`ns` + `overlap=1 ring=8`) đứng cạnh `xns` để hiệu số chỉ còn MỘT biến, vì chưa ai đo
    `ns` kèm pipeline — câu hỏi thật là pipeline có ăn khớp với một nửa vector lệch 145,9 M/45,2 M hay
    không: **có**, và nó mua thêm lãi chứ không mất — trên card thật **3,81 → 3,91 kt/s (+2,6 %)**,
    `xchg` host **352+397 → 313+363 ms**; trên máy này cùng phép đo là **4631,2 → 4268,7 ms/bước**.
    Recap 5e, sáu nhánh ở bước 40: `w1m` **1,93** · `x0m` **3,61** · `xns` **3,81** · `xno` **3,91** ·
    `x0a` **4,12** · `w1a` **2,31** kt/s ⇒ hệ số hai-rank/một-rank **1,78×** cho adamw (lần thứ tư, cặp
    card thứ tư, bốn lần đều trong 1,78–1,85×), **1,87×** cho midpoint, **1,97×** cho `ns`.
    **Cái mà run này vẫn không đóng**: chất lượng Muon trên T4 ở **run dài** — 40 bước chỉ là thước tốc
    độ, ô đó cần một phiên chứ không phải một nhánh. **Ô đó đã đóng bằng một phiên** (31/10,
    [`runs/kaggle-muon-qual-t4.log`](runs/kaggle-muon-qual-t4.log), cặp card thứ bảy `7a8e6b76`/`18d56cd4`,
    train + chấm trong cùng phiên, **7,96 h**): `world=2 opt=muon zero_cut=ns` chạy 8.800 bước =
    **108,13 M token**, loss **0,8849** (ema 0,8799), kt/s trung bình **3,871** — thước tốc 40 bước của
    5e (`xno` 3,91) đúng cho 8.800 bước với sai số 1 % — và `--bitnet` **116/500 = 23,20 %**,
    **in-range 116/118 = 98,31 %**: gần mốc 118/500 của 2.1 mà chỉ cần 74 % số token của mốc đó.
    Không phải A/B (hai biến cùng đổi: optimizer + global batch 12.288 token), và **lịch LR chưa chạy
    trọn** vì `exit_tokens` để mặc định ⇒ lr cuối 1,42e-04 = 2,36× `lr_final` — hai nguyên nhân trong
    code đã được tìm ra và vá ngay sau phiên đó (micro-batch thay vì bước global, và một cosine bị cắt
    trong im lặng; xem §Nghiệm thu + cổng `lr_schedule.py`), và **phần đo cũng đã đóng**
    ([`runs/kaggle-muon-anneal-t4.log`](runs/kaggle-muon-anneal-t4.log), cặp card thứ 13 `34eb473e`/`4acdbeb8`,
    leg `resume_leg=1` nối `ckpt_last.pt` của phiên trên thêm **3.297 bước** tới **144.961.536 token**,
    **3,31 h**: `[lr] cosine completes here`, `--bitnet` **118/500 = 23,60 %, in-range 118/118 = 100 %** —
    tức con số deployed của 2.2 là *cùng mức token* với mốc 2.1, không phải "116 câu bằng 74 % token";
    cả kế hoạch tiêu **11,27 h trên card**), và per-case của chính 2 câu đó
    ([`runs/kaggle-percase-t4.log`](runs/kaggle-percase-t4.log), kernel chấm-only **606 s**, cặp card thứ 14,
    leg 6 từ đó in `[percase]` json vào log: **GAINED đúng `-861 + 421` và `-73 + 920`, LOST 0, 118/118
    reproduced trên host+card khác**). Chi tiết + hai hệ quả
    (0/382 ngoài dải, master Muon lượng tử hoá thưa `0=84,4 %`) ở §Nghiệm thu. Lệnh tốc độ của leg 5e
    vẫn giữ: `python3 scripts/kaggle_push.py --set world=2 --set mucut=1`
    (`w1m / x0m / xns / xno / x0a / w1a`), còn phiên chất lượng cần `--set train_zero_cut=ns` — key mới,
    vì leg 5 chưa từng truyền `zero_cut`.

### C. 0,85 s/bước của DP — quy kết **xong**, và thủ phạm to nhất không phải exchange

* **Hiện trạng — Đóng bằng phân tách của MỘT run, không bằng hiệu số hai run**: trên 2× T4 một rank cùng
  batch/rank là **2,23 kt/s · 917 ms/bước**, hai rank mất **~1.760 ms/bước/rank** (`phases=1`,
  `runs/kaggle-phases-t4x2.log`), trong khi cột `xchg` cũ chỉ **239 ms**. Bảng T4 cộng lại **100 % trên cả
  hai rank** (`1756,5 of 1756,5 ms/step`, chỗ chưa quy kết **0,1 ms**), và khoản 0,85 s cũ giờ có tên:
  **`data` 468 ms** (card ngồi không, xem bullet Bước 2) **+ `gather` 133 ms** (nửa exchange mà cột cũ
  không đo — `239/(239+133)` tức cột đó chỉ nói **64 %**) **+ `barrier` 164 ms của rank 0** (nằm trong
  `reduce`, không cộng thêm). Con số ngoại suy từ 3060 ("còn ~0,37–0,6 s") ngả về phía **0,6 s**: trên
  T4 hai lệch nhau `435 : 133` = 3,3× chứ không 0,72×, vì `reduce` ở đó gộp cả chờ barrier mà `gather`
  thì không.
* **Bước 1 (không đổi thuật toán) — XONG**: `phases=1` in `[phase]` cho mỗi rank, `zg/data/fwd/bwd/
  reduce/norm/apply/gather/sync`, **host** (`steady_clock`) và **gpu** (`cudaEvent`) cạnh nhau, cộng theo
  `log_every`; `barrier` tách riêng thành `ms/step · số lần chờ`. Kèm hai sửa số học trong log: dòng
  `[step]`/`[bench]` in `xchg <reduce>+<gather> ms`, và `tests/phases.py` (cổng 9) giữ ba bất biến —
  phủ ≥ 90 % ms/bước trên cả hai rank, **hai rank chạy cùng số barrier mỗi step**, và thế giới `world=1`
  không được có thời gian trong `reduce`/`gather`. Giá của thiết bị đo: **+0,2 %** (cửa 5 %), `2036` vs
  `2041 ms/step` ở shape thật.
* **Bước 1b — XONG, đúng shape T4 trên 2× card**: `python3 scripts/kaggle_push.py --set world=2 --set
  phases=1 …` (knob trong CFG), log [`runs/kaggle-phases-t4x2.log`](runs/kaggle-phases-t4x2.log), đọc ở
  §Cùng bảng đó trên 2× T4. Ba câu hỏi đã có đáp: exchange hai pha là **`435 + 133 ms` host/rank/bước**;
  `barrier` là **164 ms ở rank 0 và 47 ms ở rank 1** — và cái lệch 3,5× đó không phải protocol, nó là
  **card của rank 1 chậm hơn ~12 %** (`fwd 234` vs `205`, `bwd gpu 731` vs `662`) cho cùng một lượng việc;
  `bwd host < gpu` dịch sang bước sau đúng như trên 3060 (`sync = 0,0 ms` vì exchange tự chặn stream).
  Câu hỏi mà bảng này **tự mở ra** — và là việc còn lại của C — là vì sao `data` to đến thế trên
  `/kaggle/input`.
* **Một thứ lộ ra khi viết gate `[guard]` — ĐÃ ĐÓNG (cổng 11, `tests/dp_teardown.py`)**: rank **từ chối**
  thì exit(rc=2), còn peer không biết gì — nó spin tới hết `barrier` timeout **300 s** trong khi vẫn giữ
  pipe stdout, nên `subprocess.run` của test kẹt theo; `tests/muon_dp.py` vì thế phải poll log tìm dòng
  từ chối rồi `killpg` process group. Trong train thật, nhánh đó là một rank OOM/NaN/crash và rank kia
  ngồi chờ 5 phút — trên Kaggle là 5 phút tính tiền và tính quota, và trên `nvidia-smi` là "resume mà
  chỉ có 1 GPU chạy". Đã sửa đúng như kế hoạch: `Ctrl` có `pid[2]`+`alive[2]`, vòng spin của barrier đọc
  cả hai, cộng thêm `/proc/<pid>/stat` cho những cái chết không kịp ghi gì (SIGKILL) và cho zombie —
  `kill(p,0)` không phân biệt được hai case đó. Đo: **0,49 / 0,45 / 0,26 s** cho ba nhánh chết,
  `/dev/shm` được giải phóng trên mọi đường thoát, rank 0 `waitpid` rank 1 trên mọi đường thoát nên
  không còn process mồ côi giữ GPU. Chi tiết đặt tên trong mục *Một rank chết lúc resume*.
* **Bước 2 — `data` trước, vì nó là 0,47 s card ngồi không mỗi bước và xoá được mà không đổi thuật
  toán: ĐÃ ĐÓNG (run `tritueviet/sow-math-22-datawarm-t4`, `runs/kaggle-datawarm-t4.log`)**.
  `sample()` lấy B=4 cửa sổ 512 token ở 4 offset **ngẫu nhiên** = ~4 trang 4 KB trên mount
  `/kaggle/input`, và mỗi fault được trả ~120 ms. Knob `data_warm=1|2` (`Dataset::open`): **1** =
  `madvise(WILLNEED)` + một lượt đọc tuần tự toàn bộ 291 MB (mất RAM = 0), **2** = chép hẳn corpus vào
  RAM rồi bỏ mapping (291 MB/rank). Determinism không đổi — cùng seed, cùng offset, loss bước 10 lệch
  1e-4 giữa các nhánh, cổng parity và `dpcheck` vẫn xanh. Số đo trên đúng cặp T4, bốn nhánh cùng shape
  (`--set probe=1`): `leg5` (warm=0) **2,99 kt/s** với `data 1.950 ms` của bước 4.301 ms, còn
  `syn`/`pf`/`ram` đều **~4,2 kt/s** với `data ~320 ms` ⇒ **+40 % throughput**, trả một lần 139 s
  prefault (mount đọc tuần tự chỉ được **1,9 MB/s**). **Default: `1` trong harness Kaggle**
  (`scripts/kaggle_push.py` `DEFAULT_CFG`), engine vẫn `0` — vì trên ext4 của máy này prefault đo được
  17,7 MB/s và cái knob chỉ đường random-read của mount là chậm. `warm=2` không nhanh hơn `warm=1` mà
  tốn thêm 277 MiB/rank ⇒ không dùng. Hai bài học về cái thước (gpu-column alias ở `accum>1`, và thứ
  tự nhánh làm `ram` copy trông như 0,28 s) viết trong log; cổng `[slots]` của `tests/phases.py` giữ
  cái thứ nhất không quay lại.
* **Bước 2b — `data` còn lại là một phép chép, và xoá nó đi KHÔNG ngắn hoá bước: ĐÃ DỰNG, số T4
  ĐÃ VỀ (`pin_h2d`, leg 5f)**. `embed`/`ce_l2wrap` upload ids và CE target bằng
  `cudaMemcpy` HostToDevice từ pageable memory; đường thay là `stage_upload()` trong `src/core.cu` —
  ring 8 slot `cudaHostAlloc`, `cudaMemcpyAsync` trên stream tính, một `cudaEvent` mỗi slot và slot chỉ
  bị refill sau khi event của chính nó xong (`cudaHostAlloc` thất bại thì tự về đường chặn). Knob
  `pin_h2d=0|1` tồn tại để **đo** chứ không để dùng: hai đường chạy trong cùng một session, trên cùng cặp
  card. Cổng `[h2d]` của `tests/phases.py` chốt số học bằng `dpcheck` (grads **1,043e-07** với sàn
  **1,192e-07**, weights **2,957e-08** với sàn **1,828e-08**) — lỗi mà nó được viết ra để bắt là slot bị
  refill trước khi copy của nó chạy, tức kernel đọc ids của micro-batch trước.
  **Kết quả đo trên máy này (`runs/local-h2dpin-3060.log`, tám nhánh = {synthetic, corpus} × {`world=1`,
  `world=2`} × {`pin_h2d=0`,`1`}, có lượt chạy hai lần để lấy sàn): cột `data` sập đúng như dự đoán**
  (`197,8/198,3 → 0,6/0,6` host ở `world=1`, `429,2/428,7 → 0,9/1,1` ở `world=2`, gpu của nó vẫn `0,2`)
  **nhưng bước thì không**: toàn bộ số đó dồn sang cột `fwd` host (`830,2 → 1258,3`) trong khi `fwd` gpu
  đứng yên (`823,8 → 824,5`); `world=1` nhỉnh **+8,6 / +7,8 ms** (≈ +0,5 %, sàn trong-nhánh 4,3 / 3,5 ms),
  `world=2` **+23,8 rồi −16,8 ms** — dấu không ổn định, trung bình **+0,3 %** = không phân biệt được với 0.
  Cơ chế: hàng đợi vẫn phải cạn trước lần readback loss 4 byte ở cuối `fwd`, đi bằng đường copy nào cũng
  vậy — **cái chờ đổi *cột*, không đổi *bước***. Giả thuyết của §C ("xoá memcpy là lấy lại 0,47 s card
  ngồi không") từng có vẻ chờ một máy khác: trên 2× T4 cột host cộng lại **bằng cả bước** (`2668,6 of
  2668,7`, `runs/kaggle-datawarm-t4.log`) mà GPU chỉ chạy `1075,6 ms`, tức card ngồi không ~60 % và ở
  đó một ms host LÀ một ms bước. **Số đó không đứng — nó đọc từ cột gpu bị hỏng.** Cột ấy ngày trước
  một event pair mỗi pha, nên ở `accum=3` chỉ window của micro-batch cuối sống sót (chính cái bug mà
  cổng `[slots]` của `tests/phases.py` được viết ra để bắt, và comment trong `PhaseClock` đã gọi đúng
  tên `data 320/0,1` của log đó); nhân lại đủ ba window thì cùng cửa sổ đọc `2670,2 of 2668,7` =
  **100,06 %**, và `probe_pf` là **100,08 %**. Leg 5f đo thẳng bằng binary đã sửa
  (`runs/kaggle-h2dpin-t4.log`, `p0`/`p1` cùng session trên cùng cặp card, 40 step mỗi nhánh): `data`
  **320,7/0,2 → 0,4/0,1**, `fwd` host **634,9 → 955,2** trong khi `fwd` gpu **634,8 → 634,0**, và cột
  gpu **bằng 100,0 % của bước ở mọi window** — bước không ngắn ra mà còn **dài hơn**: trung bình bốn
  window `2850,7 → 2869,8 ms` (**+0,7 %**), recap `4,33 → 4,20 kt/s`. **Hai máy giống nhau**;
  `pin_h2d` là một phép đổi nhãn cột, mặc định giữ `1` vì biên độ ngang nhiễu và chưa có shape nào nó
  thắng. Việc tiếp theo nếu còn đuổi cái chờ đó không phải `pin_h2d` mà là **bỏ lần readback loss mỗi
  step** (đọc `lv` về host ngay tại chỗ) — chưa làm, vì nó đổi cả dòng `[step]` lẫn nhịp log và chưa
  có gì buộc phải đổi.
* **Bước 3 (thuật toán) — ĐÃ LÀM, số đo T4 ĐÃ VỀ (28/10)**: bucketed exchange overlap
  (`overlap=1 ring= win_mb=`, mục *Exchange overlap* ở trên + cổng 10 `tests/dp_overlap.py`). Phần
  exchange **không phải** barrier — `568 − 164 ≈ 404 ms` ở rank 0, `458 − 47 ≈ 411 ms` ở rank 1 — nay
  được phép đi trên stream copy trong lúc backward còn tính, và nó **đi thật**: `ring=12` trên shape
  11-window thả **cả 11 window trên điểm release ở mọi step**. Trên máy dev (hai rank chung MỘT card
  nên thời gian là thứ tham khảo): `xchg` host **44,3 → 32,9 ms**, bước **74,6 → 67,1 ms**, **13,75 →
  15,85 kt/s**. Barrier thì **không** đổi: nó đã backoff (`sched_yield` sau 1 K vòng, `usleep(20)`
  sau 8 K), và 164 ms của rank 0 vẫn là giá của tấm card chậm hơn — overlap đổi **người chờ**, không đổi
  tổng thời gian chờ khi hai card lệch nhau 12 %. Hai câu hỏi chỉ T4 trả lời được, và nó đã trả lời cả hai
  (bullet dưới): (i) **độ sâu ring nào đáng** — đáp số là *câu hỏi sai*, vì cái đáng là ngân sách staging,
  mọi ring cho cùng tỉ lệ window rời sớm ≈ 1/23; và (ii) kết luận "2 rank = một rank + một nửa bộ nhớ"
  **không phải overlap đổi**, mà là `w1` — với sàn cùng shape per-rank, hai rank nhanh gấp **1,85×**.
* **Run đo overlap + `w1` — ĐÃ CHẠY XONG (28/10): `tritueviet/sow-math-22-overlap-t4`**, log
  [`runs/kaggle-overlap-t4.log`](runs/kaggle-overlap-t4.log). `world=2 phases=1 ovl=1 ovl_steps=40
  ovl_ring=2,8`, tắt `gradcheck/ckpt_equiv/bench/train/eval`, **giữ `dpcheck=1`** để cả hai mode exchange
  đều được dpcheck trên card thật (leg 3c chạy mỗi mode HAI lần, `--dp2` so với chính nó để có sàn noise
  thật thay vì một hiệu số bằng 0). Bốn nhánh: `x0` (overlap=0) **3.345,1 ms · 3,77 kt/s**, `w1` (MỘT
  rank) **2.963,2 ms · 2,07 kt/s**, `x2` **3.176,9 ms · 3,84**, `x8` **3.181,9 ms · 3,84**.
  Diễn tập trước khi nộp (`SOW22_WORK`, `sm=86`) bắt được hai bug in của leg 5c, run thật vì thế có đủ
  cả hai rank trong mỗi nhánh. Hai thứ run này đẻ ra:
  **(i)** nghiệm thu của C **đã đạt** (xem bullet dưới), và
  **(ii)** một kết luận ngược với mọi kỳ vọng: overlap chỉ **+1,9 %** trên T4, vì
  `STAGE_ELEMS` (32 MB) bị **chia cho `ring`** nên window mỗi pha lớn đúng theo ring và **tỉ lệ window
  rời sớm ≈ 1/23 không đổi theo ring**. Knob thật là ngân sách staging, đã bắt được trên máy này ở đúng
  191 M params: `ring=23 win_mb=16` (736 MB pinned) → **23 of 23** (mục *Exchange overlap*, phụ lục
  `runs/local-dp-overlap-3060.log`). Việc còn lại của C **không còn là code** mà là một nhánh đo, và nhánh
  đó đã nằm trong danh sách mặc định của harness (`ovl_ring="2,8,23@16"` từ chính ngày 28/10).
* **Cái knob mặc định, và nó đã lật như thế nào**: lời hứa "mặc định sẽ lật SAU nhánh `23@16`, không
  trước" giữ đúng nghĩa đen của nó — nhánh đó vừa có số trên hai card thật
  (`runs/kaggle-dpres-t4.log`, 40 bước/nhánh, corpus gắn vào, 191 M params): **4,01 kt/s** ở
  `overlap=0` · **4,07** ở `ring=2` · **4,18** ở `ring=8` · **4,15** ở `ring=23 win_mb=16`, tức
  **+1,5 / +4,2 / +3,5 %**. `w1` cùng run = **2.18 kt/s** ⇒ hai rank = **1,84×** một rank, lặp lại
  1,85× của log trước trên cặp card khác. Nhánh ngân sách làm ĐÚNG điều mô hình dự đoán trên card
  thật (**23 of 23** window rời sớm ở **cả hai** rank, `counter wait` của rank 0 **345,6 → 128,3 ms**,
  ÷ 2,7) và **không** mua thêm tốc độ nào so với `ring=8`: cái chờ nó gỡ khỏi rank 0 là cái rank 1
  đang cầm (**368,3 ms**). Vì thế mặc định mới là **`overlap=auto`** (bật khi `world>1` +
  `grad_ckpt=1`, tắt ở còn lại — không bật bừa lên `grad_ckpt=0` nơi protocol chỉ trả tiền mà không
  giấu được gì) và **`ring=8`**, nhánh trả lãi mà không mua thêm byte pinned. `23@16` vẫn nằm trong
  danh sách nhánh của harness vì nó là bằng chứng cho *cơ chế*, không phải cho *mặc định*.
* **Nghiệm thu — ĐẠT, và đạt mà không cần overlap**: trên đúng cặp T4, **hai rank 3,84 kt/s so với một
  rank cùng batch/rank 2,07 kt/s = 1,85×** (93 % của mức lý tưởng 2×); bảng phân tách cộng lại **100 %
  trên cả hai rank, cả bốn nhánh** (`3345,1 of 3345,2 ms/step`, chỗ chưa quy kết 0,1–0,2 ms). Con số
  `w1` cũ 2,23 kt/s ở §C là từ cặp card và shape khác — cặp 28/10 là cặp thứ ba (UUID trong log), nên
  so với 2,07 chỉ có cấu trúc, không có ms. Điều nghiệm thu **không** nói: DP không phải là cách nhanh
  nhất để có thêm token — nó là cách duy nhất để có thêm *chỗ chứa* (4,34 GB/rank ở `world=2` so với
  5,05 GB ở `w1`, cùng shape per-rank), và 1,85× là lãi suất của chỗ chứa đó.
* **Còn mở sau run 28/10**: (ii) **`opt=muon` + `world=2` trên 2× T4** là ô duy nhất còn nguyên —
  chưa từng chạy, xem §B — **và nay đã đóng bằng `runs/kaggle-muon-dp-t4.log`** (leg **5e**, nộp 29/10,
  **723 s**, cặp card thứ năm, năm nhánh × 40 bước `overlap=0` + corpus thật): midpoint để **72/72** ma
  trận cho rank 0 (`apply` 577,5 vs 10,8 ms gpu), `zero_cut=ns` chia thành 36/36 (**280,3 / 274,8**) và
  mua **+8,7 % kt/s** (3,34 → 3,63) — trong lúc byte exchange tăng 1,53× mà tổng thời gian hai cột
  `reduce`/`gather` lại **giảm 23 %**, vì ở `ring=1` chúng đo **cửa sổ chờ** chứ không đo chép. Muon ở
  world=2 còn chậm hơn AdamW **7,1 %**, so với **16,6 %** ở world=1; hệ số 2 rank/một rank của cặp điều
  khiển adamw là **1,85×** — lần thứ ba con số đó tái hiện, trên cặp card thứ ba khác. Hai ô kia đã đóng
  bằng `sow-math-22-dpres-t4` (nộp 28/10, **998 s**, log
  `runs/kaggle-dpres-t4.log`): (i) nhánh **ngân sách staging** trên hai card thật — 23 of 23 ở cả hai
  rank, `counter wait` ÷ 2,7, và +3,5 % tốc độ (không hơn `ring=8` — xem bullet ngay trên); và
  (iii) **`ckpt_last.pt` + `.r{0,1}.swod` trên card thật** — ba nhánh `ref` / `split` / `resume` ở
  `world=2`, `log_every=1`, cắt ở step 12: file 764 MB × 3, `399/399` + `4/4` slice, `adam_step=12`,
  `sampler walked 36 windows`, `lr` khớp từng chữ số, và **step 13 có |dloss| = 0,0000**.
* **Cái thước của leg 5d sai, chứ không phải cái resume — và đó là một bài học về mọi phép so loss
  ở scale deploy**: verdict in ra `max |dloss| = 0,0313` (vượt ngưỡng 2e-4 từ step 18), nhưng hai
  nhánh `ref`/`split` — cùng một lệnh, chưa cắt gì — **đã tách nhau từ step 5**, và tách ở đúng
  ±0,0001, tức độ phân giải của chữ số loss được in. Ở 191 M params trên T4, hai process không cho ra
  cùng một quỹ đạo: đó chính là "run-to-run floor" mà `dpcheck` đo từ đầu bằng gradient
  (`1,192e-07` cạnh sàn `1,490e-07`) — chưa ai dịch nó sang NGÔN NGỮ LOSS. Cho nên "quỹ đạo sau khi
  nối có khớp không" phải so vào một **sàn đo được**, không so vào 0; bằng chứng resume ở đây là tính
  **liên tục** (không bước nhảy tại 13, trong khi các bước 10–12 quanh nó đã ±0,0001), không phải bằng
  0. Lần nộp sau leg 5d thêm nhánh **`ref2`** (nguyên văn như `ref`) để có con số sàn đó — nó đã chạy
     trên máy này (`--set dpres=1`, `world=2` hai rank một card, 20 step, cắt ở step 8): **sàn
     `ref` vs `ref2` = 0,000200**, `ref` vs `split` **trước** điểm cắt = **0,000000**, **sau** điểm cắt
     = **0,000200 = đúng 1,0× sàn**, và **không bước nào** vượt ngưỡng 4× sàn — cả nhánh nối lẫn control
     không checkpoint. **Số ở đúng scale deploy đã về (`runs/kaggle-h2dpin-t4.log`, 31/10): sàn loss
     191 M params trên hai card thật = 0,024500**, tức ngưỡng 4× là **0,098** — và nó đọc lại luôn nghi
     vấn của log `dpres`: hiệu số 0,0313 mà leg đó in ra (cùng shape, cùng 30 bước, cặp card khác) nằm
     **trong** sàn của chính nó. Phép đo thật của lần này: pre-cut (1..12) **0,000300**, post-resume
     (13..30) **0,009800 = 0,4× sàn**, step 13 **0,000100**, `first step over it: none, none` cho cả
     nhánh nối lẫn control. Cái thước vì thế giờ tự chứng minh nó đo đúng thứ nó nói: cùng một verdict
     PASS cho resume và cho nhánh không có checkpoint nào, tức "khớp sàn" không còn là một lời miễn tội.
* **`out_dir` ghi không được từng làm engine SIGSEGV, và nó lộ ra đúng lúc chạy cái thước ở trên**:
  `system("mkdir -p "+out_dir)` bỏ luôn kết quả, nên một path không tạo được (trên máy này là
  `/kaggle/working/run1`, vì kernel mang `out_dir` theo CFG chứ không theo `SOW22_WORK`) khiến `fopen`
  trả null và `fprintf(csv,...)` của dòng bước đầu tiên chết với rc=139 — chết **sau** fork, nên điều
  duy nhất in ra là `rank 1: rank 0 is gone`, còn vì sao rank 0 đi thì không ai nói. `src/train.cu` giờ
  tạo thư mục bằng `mkdir()` từng thành phần, **trước fork**, và từ chối rc=2 kèm path + `errno`
  (`/kaggle: Permission denied`); `plan=1` không bị soi vì nó không ghi gì. Handle `csv` cũng được kiểm
  ở chỗ dùng. Ba cổng `dp_teardown` / `muon_resume` / `ckpt_equiv` vẫn xanh sau bản vá.
* **"Resume ở scale V221" hoá ra cần một thứ chưa port, và cái bẫy nó vừa cắn**: ô trống (iii) từng ghi
  là "resume V221-scale", tức shape mà 2.1 deploy — `vocab_map.npz` mode `compact` renumber 65536 → 221,
  id lớn nhất trong `math_add8m.bin` là **41693**. Khi ấy 2.2 **chưa có vocab map**: `Dataset` đọc id nguyên
  ven từ file, nên hạ `vocab_size` xuống dưới id đó không phải là "model bé lại" mà là **gather và
  scatter-write ra ngoài bảng** — tensor hàng xóm bị ghi đè, không ai in ra dòng nào. Rehearsal đầu tiên
  của leg 5d (`vocab_size=1024` + corpus thật) vì thế in `blocks.0.ffn.value.weight` grad
  **2.196e+03** thay vì **1,1e+01**, và nhánh resume "lệch" nhánh không cắt **0,0288** ở loss — toàn bộ
  là bóng của một id ngoài bảng, không phải của DP; bằng chứng là cùng shape ở `vocab_size=65536` thì
  hai phiên khớp nhau **từng chữ số in ra**. `src/data.cu` giờ quét (1 M token đầu đọc tuần tự, cộng
  **128 probe trải đều** phần còn lại — con số 128 là trần, không phải mật độ: mỗi probe sau phần đầu
  là một trang 4 KB ngẫu nhiên, `runs/kaggle-datawarm-t4.log` đo một trang như thế ~275 ms trên mount
  `/kaggle/input`, nên stride cố định 1 M token sẽ tính tiền ~140 trang cho corpus này và ~5.000 cho
  corpus 5 GB **mỗi process**; ở `data_warm=1` (mặc định) các trang đã resident nên phép quét không
  tốn thêm gì) và **từ chối file** khi có id ≥ `vocab_size` — chạy trên máy này, đúng config `[scan]`
  của cổng 13: `733707 of 1048704` id ngoài bảng (`1<<20` token tuần tự + 128 probe),
  `largest seen 41693`. Còn muốn đo thật ở scale V221 thì `vocab_map.npz` phải được port
  trước — **việc đó giờ có tên và có số: §D**, đọc in-tree trong `src/vocab.cu`, bật bằng
  `vocab_map=auto`, nghiệm thu bằng cổng 13.
* **Ba tầng của một giả thuyết, hai tầng bị loại bằng đo**: (a) `shm_mb=512` để "một vòng thay 23 vòng,
  cắt ~86 barrier" **không có tác dụng** — run đó in ra đúng `4194304-element window x 23 iters` như
  mặc định và `2046 ms/step` như `2036`. (b) Lý do **không phải** "device scratch kẹp" như ghi ban đầu:
  `plan_window()` lấy `STAGE_ELEMS = 1<<23` floats (32 MB) chia đôi cho hai rank rồi **chia tiếp cho
  `ring`**, và `shm_mb=` chỉ nuôi nhánh mặc định đó. (c) Nên (a) hoá ra là một nửa của kết luận đúng:
  ngân sách không đổi thì đổi ring chỉ đổi *kích thước* window chứ không đổi số byte đang bay ⇒
  `ring=23 win_mb=16` (736 MB pinned) mới là nhánh đổi được số, và nó đổi thật trên máy này (2/46 → 23/23).

### D. `vocab_map.npz` đã port — và nó đổi luôn **cái model** đang được so với 2.1 — ✅ đóng bằng cổng 13

* **Việc này từng bị đẩy ra ngoài tracking** (đuôi §C: "đó là một việc thuật toán, chưa nằm trong
  tracking nào ở trên"). Nó không phải một tối ưu tốc độ mà là **điều kiện để đo đúng scale**: 2.1 deploy
  ở `compact` V221 = **90.760.704 param** (`2.1/sow-math/RUNS.md` §17, `[vocab] map compact: 65536 -> 221`,
  sha1 `3d817e1edcb3`), còn mọi run 2.2 từ trước tới giờ ăn id **nguyên ven** ở `vocab_size=65536` =
  **191.084.544 param**.
* **Đường đã chọn: reader in-tree, không artifact trung gian.** `src/vocab.cu` (541 dòng) tự giải
  đúng cái mà `np.savez_compressed` viết ra — ZIP central directory, **DEFLATE** viết tay theo kiểu
  `puff`, header `.npy` v1/v2-3, CRC-32 và SHA-1 — nên `vocab_map.npz` của 2.1 đi vào engine **nguyên
  file**, không cần numpy ở lúc chạy và không cần một bước convert dễ quên. Không link `zlib` vì cùng
  lý do khiến `-lcuda` làm fail link trên image Kaggle CUDA 12.8: thư viện đó không phải luôn có
  symlink cho linker (`Makefile` ghi rõ).
* **`compact` nghĩa là renumber đúng MỘT chỗ** — `Dataset::sample()` (`src/data.cu`), giống
  `Sampler._load` của 2.1 — nên `x` và `y` cùng đi qua một bảng `fwd[65536]` (id lạ rơi vào `unk=220`),
  `prefix` thì id đi nguyên và `V = old_max+1`. Map **quyết định `vocab_size`**; cầm tay một
  `vocab_size=` mà map contradict ⇒ **rc=2** chứ không bị ghi đè im lặng. `corpus_tokens` của map phải
  bằng độ dài file: sai là **FATAL** đúng như 2.1, vì một map build từ corpus khác sẽ đánh số lại
  nhầm id mà loss curve không bao giờ tự kể.
* **`.vmap` vì SOWC giữ nguyên byte-compatibility**: cfg8 là *positional* nên không nhét thêm khoá
  nào vào được, và định dạng checkpoint đã có một vết thử sai ở chỗ đó. Identity của map do đó đi
  trong một side file text cạnh `ckpt_last.pt` / `sow-final.pt` — cùng pattern với `.r{0,1}.swod` và
  `.mub.r{0,1}`. Resume kiểm **bốn** trạng thái: cùng map (pass), map khác sha1 (**rc=2** "Different
  bytes"), có map mà checkpoint không record (**rc=2**), và **có record mà không bật map** — trường hợp
  cuối là cái cfg8 **không** bắt được, vì `V=221` khớp và không có gì trong file nói 221 hàng đó *nghĩa
  là gì*.
* **Số của shape, đo bằng `plan=1` trên máy này** (log §3–§4 của
  [`runs/local-vocabmap-3060.log`](runs/local-vocabmap-3060.log)): `V=221` ⇒ **90.760.704 param** (đúng
  con số 2.1 cite), `fp32 optim static` từ **3,06 GB** xuống **1,35 GB**, `emb+head` từ **52,7 %** số
  param xuống **0,37 %** (339.456 = `2*221*768`), và đúng 72 ma trận mà Muon nhận từ **44 %** lên
  **93,6 %** (84.934.656 — đếm từ checkpoint V221 mà chính cổng 13 ghi, `out_vocab/v221/sow-final.pt`:
  6 ma trận `.weight` mỗi layer, `att.{receptance,key,value,output}` + `ffn.{key,value}` — cùng bộ 72
  §B nói tới). Nói cách khác hơn nửa model 2.2 tới giờ là **bảng embedding 65536 hàng cho một corpus có
  220 token**.
* **Giá TỐC ĐỘ của map, đo trên máy này** (log
  [`runs/local-vocabmap-speed-3060.log`](runs/local-vocabmap-speed-3060.log)): map chỉ **đặt `V`**, không
  đụng đường đi của một bước, nên mọi `kt/s` của `V=65536` trong README và trong `runs/` **đứng nguyên**.
  Còn ở đúng shape deploy (L12 D768, seed 42, corpus thật, từng nhánh một trên cùng card, `ce_chunk=512
  accum=1`), `V=221` chạy **nhanh hơn 29–37 %** với **gần một nửa VRAM**:

  | tok/mb (`mb`×1024) | ckpt | `V=65536` | `V=221` | Δ | `peak` hai nhánh |
  |---|---|---|---|---|---|
  | 1024 | 0 | 3,96 | **5,44** | **+37 %** | 10,31 → **8,06 GB** |
  | 1024 | 1 | 3,20 | **4,13** | **+29 %** | 4,21 → **2,01 GB** |
  | 2048 | 1 | 3,84 | **5,02** | **+31 %** | 4,77 → **2,61 GB** |
  | 4096 | 1 | 4,23 | **5,61** | **+32 %** | 5,89 → **3,81 GB** |
  | 2048 và 4096 | 0 | **OOM** | **OOM** | — | trần **không nhích** |

  Hai chỗ phải đọc kèm. **(a)** Khoản mua được là của **CE + embedding**: mỗi bước chấm 221 logit thay vì
  65536; một buffer `[1024 × 65536]` fp32 là **268 MB**, nên Δ`peak` **2,25** ở 1024 token ≈ **9 buffer**
  như thế (các cột `GB` của `[step]` chia `1073741824` — thực chất là **GiB**). State tĩnh `graph`
  **2,85 → 1,35** = đúng `16 B × 100.323.840` param bỏ đi, tức 1,495 và chính là hiệu 2,85 − 1,35. Ở 2048
  tok/bước tức là **533 → 408 ms**, 4096 là **968 → 730 ms**. **(b)** `grad_ckpt=0` vẫn **OOM ở CẢ HAI
  bảng tại 2048 token** — trần của chế độ không checkpoint là **activation, không phải vocab**, nên map
  không đổi kết luận "`grad_ckpt` là điều kiện tồn tại trên T4"; nó chỉ đổi **điểm bắt đầu** (cùng 1024
  token mà 8,06 GB thay vì 10,31 GB). Một epoch trọn 145,48 M token ở `V=221` trên máy này là **~8,1 h một
  card** (5,02 kt/s ở 2048 tok/mb) — **con số 3060**, chưa phải T4: tỉ 0,59× của cặp card đo ở shape cũ
  **không tự suy** sang shape mới, vì shape mới đổi cả `emb`/`head` lẫn độ rộng của CE.
* **Hệ quả cho §B, và nó đi ngược hướng có lợi cho 2.2**: `116/500` rồi `118/500` của 2.2 đo trên model
  **191,08 M / V=65536**, còn đối chứng 2.1 (`118/500`, in-range `118/118`) là **V221 / 90,76 M**. Câu
  "2.2 chạm mốc 2.1 bằng 74 % số token" vì thế so hai model **khác nhau**, và khác theo hướng bất lợi
  cho 2.2: loss khởi điểm của nó là `ln 65536 = 11,09` thay vì `ln 221 = 5,40`, và mỗi bước CE đọc
  65536 logit thay vì 221. Từ bản vá này câu "2.2 ở **đúng shape deploy của 2.1** được bao nhiêu" mới
  là câu đo được, và nó **đã đo xong trên 2× T4**: `--bitnet` **118/500 = 23,60 %**, in-range **118/118 =
  100 %** — bằng đúng mốc 2.1 trên cùng một model (`runs/kaggle-v221-qual-t4.log`, bullet cuối §D); **số tốc
  độ** của cùng shape đó cũng đã về: **+34,3 %** kt/s trên card thật.
* **Cổng 13** `tests/vocab_map.py` (345 dòng, **36 checks / 0 fail**; nguyên văn lần chạy + **bốn phép đo
  kèm theo** ở [`runs/local-vocabmap-3060.log`](runs/local-vocabmap-3060.log) — dòng từ chối, `plan=1`,
  đếm phổ tham số, và **§5: leg 3c diễn tập đúng như kernel sẽ gọi**, map lấy từ layout của blob chứ
  không phải từ 2.1 trực tiếp; thư mục `out_vocab/` chỉ còn
  khi `KEEP=1` — bốn lần gate đều **36/36**:
  `[parse]` so **từng phần tử** với numpy bằng FNV trên toàn bộ 65536 phần tử `fwd` và toàn bộ `inv`
  — "nó load được" không chứng minh gì vì một decoder giải sai nửa bảng vẫn trả về bảng đủ dài — cộng
  bốn map synthetic để ép từng nhánh format (dynamic multi-block, ZIP stored, long-match, `prefix`),
  và một byte lật phải bị **từ chối** chứ không được giải tiếp;
  `[remap]` ids vào model **giống nhau từng byte** với một corpus đã được numpy renumber sẵn (`x` và
  `y` cả hai), grads của hai đường đó trong `atol 1e-6 / rtol 2e-3` của `ckpt_equiv` — trên 72 param,
  bốn lần gate cho **2,3e-05 … 7,6e-05**;
  `[scan]` map phải cho **đi qua** đúng cái file mà engine không-map từ chối (`733707 of 1048704` id
  ngoài bảng, `largest seen 41693` — log §2), và engine không-map vẫn **phải** từ chối (không thì bản
  vá đã hoá thành chính cái bug nó đóng);
  `[auto]` tìm **đúng một chỗ** và khi không thấy thì nói rõ chỗ nó đã nhìn;
  `[guard]` bảy case `rc=2` + một case pass + một case `none` không áp gì;
  `[v221]` **10 bước thật** trên corpus thật ở shape deploy: `90760704 params`, `nan=0/399`, loss
  **5,4489 → 1,8949** (lần trong log §1; `ln 221 = 5,3982`, và bốn lần gate cho **5,4461 … 5,4489** ở đầu
  và **1,8949 … 1,9312** ở cuối — chênh từ chữ số thứ ba, tức chính là cái noise bên dưới), và tỷ lệ
  `max/median` **trong một họ** tham số
  (`ffn.value.weight`) là **1,19** — cái bệnh cũ là **một block to gấp ~200 lần** các block khác
  (`blocks.0.ffn.value.weight` grad **2.196e+03** thay vì **1,1e+01**), nên thước phải là họ tham số, không
  phải tổng gnorm: ở bước 1 `emb.weight` giữ **99,7 %** tổng ||g||², đó là chuyện bình thường của một
  bảng 220 token chứ không phải dấu hiệu gì.
* **Một phát hiện phụ, và nó đổi luôn tiêu chí của cổng**: loss ở bước 1 **không phải một cái thước**
  ở shape này. Mỗi lần gate in ra **hai** số: lệch **same-path** (hai lần chạy *cùng một path*, một seed —
  thang đo noise của chính phép đo) và lệch **cross-path** (mapped so với pre-remapped — đúng cái mà một
  tiêu chí phải phân biệt được). Bốn lần gate: **3,3e-03 / 5,5e-04**, **9,7e-04 / 5,2e-04**,
  **9,4e-04 / 2,5e-03**, **3,1e-03 / 4,2e-03**. Hai dải **lồng nhau hoàn toàn** (same
  `9,4e-04 … 3,3e-03`, cross `5,2e-04 … 4,2e-03`) và **thứ tự đảo nhau giữa các lần** — lần 1 và 2
  cross bé hơn same tới 6×, lần 3 và 4 lại lớn hơn. Trong lúc đó `parity_x.bin` **giống nhau từng byte**
  và grad norms khớp ở bậc **1e-05**. Mọi ngưỡng mà một cặp same-path có thể straddle chỉ là trò tung
  đồng xu, nên cổng **in** số loss và **không chấm** nó; verdict nằm lại ở ba thứ exact: ids
  byte-identical, grads trong tolerance, và các refusal `rc=2`.
  (Cùng kết luận `phases.py` đã rút ra cho cửa `|Δ|` của nó, chỉ ở đây mức phạt là một gate đỏ giả.)
* **Harness**: `--set vocab_map=auto` (hoặc một path) bật map cho **mọi** leg, và `model_args()` khi đó
  **bỏ** `vocab_size=` — để leg không chết vì chính cái guard conflict. `vocab_map.npz` của 2.1 đi
  trong blob (`WORK/data_pkg/`, 3,6 KB: một bảng int32 65536 phần tử chỉ có 220 giá trị nén gần mất
  hẳn) nên `auto` không cần `--dataset` và chạy được cả khi `do_eval=0`. Cổng 13 thành leg **3c** mặc
  định bật (`do_vocab_map=1`), và **skip với rc=0** khi không mount corpus (skip chứ không tự chế map
  để đo decoder chống lại chính nó). Leg 5g cộng `.vmap` vào "gia đình" của checkpoint cùng với
  `.r{0,1}.swod` / `.mub.r{0,1}`. `tools/sowc2pt.py` **chở map theo weights**: đọc `<ckpt>.vmap`, tìm
  map trong các nguồn ứng viên và **so sha1** với record trước khi copy thành `vocab_map.npz` cạnh
  `.pth` — vì `resolve_vocab_map(weights_path=...)` của 2.1 đúng là tìm chỗ đó; không tìm được byte
  nào khớp thì **từ chối trước khi ghi `.pth`**, để lại không artifact nào: một `.pth` không map trông
  vẫn hoàn hảo, và điểm nó nhận về là câu trả lời sai về một model chưa từng được hỏi.

* **Phiên T4 ở đúng shape deploy — XONG (03/11), log
  [`runs/kaggle-v221-qual-t4.log`](runs/kaggle-v221-qual-t4.log)**: `vutuong123/sow-math-22-v221-qual-t4`,
  `--account 3` và **không** `--dataset` (corpus qua `hf_token`, xem §Kaggle),
  `vocab_map=auto world=2 opt=muon zero_cut=ns train_steps=11797 save_every=500 eval_limit=500 do_bench=0`.
  `11797 × 12.288 = 144.961.536` token = **đúng mức token của mốc 118/500** (2.1: 145.479.034), cosine trọn
  trong MỘT phiên (`exit_tokens` do harness derive), **28.606 s = 7,95 h trên card** — dưới trần 12 h, không
  phải nối leg như `kaggle-muon-qual-t4`. **CHẤT LƯỢNG: `--bitnet` 118/500 = 23,60 %, in-range 118/118 =
  100 %, ngoài range 0/382** — bằng đúng mốc 2.1 trên cùng corpus/shape/evaluator, và đây là lần đầu hai vế
  là **cùng một model**. **TỐC ĐỘ trên T4 thật: 5,199 kt/s trung bình** (1.170 mẫu từ step 100, min 5,11 /
  max 5,28, 100 bước cuối 5,210; `xchg` 206,6 + 323,0 ms nằm ngang từ đầu tới cuối; không bước NaN) =
  **+34,3 %** so với 3,871 kt/s của run V65536, `vram 3,84 → 2,37 GB`, `graph peak 3,52 → 2,11 GB` ⇒ dải
  +29…+37 % ngoại suy từ 3060 **đúng trên card thật**. Census ternary không đổi (`-1=7.8 % 0=84.4 %
  +1=7.8 %`): bỏ 65.315 hàng `emb`/`head` không động tới hình phân phối của 72 ma trận backbone. **Còn mở,
  và không phải code**: (i) phiên không in sha256 của bản corpus tải từ Hub ⇒ "Hub == mount == bản 2.0" mới
  khớp ở size + `corpus_tokens` + map identity, chưa khớp ở digest — một job verify data; (ii) `--fp32-eval`
  **0/500** với rác cùng loại run V65536 sinh ra, tức đường sinh fp32 của weights 2.2 chưa tồn tại chứ map
  không làm model hỏng.
* **Diễn tập toàn trình 82 s, rc=0** (`SOW22_WORK` + `sm=86`, 12 bước, `eval_limit=2`): `[data]` kéo
  290.958.068 B từ Hub về cache rồi trỏ `data=` vào đó; `plan=1` in `V=221 … 90.760.704 params` và
  `fp32 optim … => 1,35 GB static`; leg 5 chạy `zero_cut=ns` trên shape thật với
  `cut at 45.207.552 (midpoint 45.380.352, moved −172.800)` — ở V221 cái cut midpoint **đã gần nằm sẵn
  trên biên ma trận**, khác hẳn V65536 nơi `ns` phải dời −50.334.720, và `[opt] Muon: 72 matrices =
  84.934.656 (94%)`, rank 0 cầm 36 của 72; `ZeRO-1` chỉ còn `Adam state 2.740.224 param (0,02 GB/rank)`
  vì 94 % số param đi đường Muon buffer (`0,16 GB/rank`). Một save ở shape này là **bốn file**:
  `ckpt_last.pt` 363 MB + `.mub.r{0,1}` 170 MB/rank + `.r{0,1}.swod` 22/25 MB + `.vmap` 396 B.
  `sowc2pt` in `[vmap] … mode=compact V=221 distinct=220 sha1=3d817e1edcb3` và ghi `vocab_map.npz` cạnh
  `.pth`; evaluator của 2.1 đáp `[vocab] compact map: 221 ids (from the 65536-id vocab)` — đường
  **map → weights → evaluator** lần đầu đi hết một mạch mà không cần `--dataset` lẫn numpy dựng lại bảng.
  Hai bug mà chính lần diễn tập này bắt được (`plan=1` thiếu `data=` ⇒ rc=2 chết ngay sau build;
  `make all` không build `vocab_check` ⇒ cổng 13 skip im lặng trên mọi kernel) đã sửa ở
  `scripts/kaggle_push.py`, nên `vutuong123/sow-math-22-v221-qual-t4` là phiên đầu tiên mà shape deploy,
  cổng 13 **và** một corpus không-mount cùng xuất hiện trong một log T4 — và nó về với **118/500**,
  in-range **118/118**, **5,199 kt/s** trong **7,95 h**: xem [`runs/kaggle-v221-qual-t4.log`](runs/kaggle-v221-qual-t4.log).
