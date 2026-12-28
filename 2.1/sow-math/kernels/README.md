# `kernels/` — 8 kernel **bf16** vendored từ RWKV-v7 `train_temp`

Nguồn: [`BlinkDL/RWKV-LM`](https://github.com/BlinkDL/RWKV-LM) → `RWKV-v7/train_temp/cuda/`
(Apache-2.0 — xem `../NOTICE`). Bản ở đây là **bản upstream, gần như nguyên văn**: upstream vốn đã là
bf16, nên lần này **không đổi dtype** — chỉ áp 4 khác biệt có chủ ý ở dưới.

> Lịch sử: 2.1 từng giữ một bản **port sang fp16** của chính 8 file này. fp16 bị bỏ (dải số của nó
> không chứa nổi residual stream — `../RUNS.md` §8–§11), nên bản fp16 đã xoá và bản bf16 này = upstream
> bf16 + 4 deviation. Bản fp16 cũ còn trong git history.

Đây là bộ kernel mà chính `train_temp/README.md` gọi là đường nhanh nhất
(`rwkv7_clampw_v3` + `*_bf16_v5` + `*_v1`) — chọn 8 cái đó, không chọn `rwkv7_clampw`,
`rwkv7_clampw128_v2`, `clampw_v3_for_h100_alt` (biến thể cùng chức năng) hay
`rwkv7_head_l2wrap_ce_bf16_v4` (gộp cả LM head; 2.1 giữ head tách riêng để CE vẫn fp32).

| File ở đây | Upstream | Thay cho, trong block |
|---|---|---|
| `sow_recurrence_bf16.{cu,cpp}` | `rwkv7_clampw_v3_for_h100.cu` + `rwkv7_clampw_v3.cpp` | `run_sow_recurrence(r,w,k,v,-kk,kk*a)` — fuse clamp decay + recurrence WKV-7 |
| `sow_tmix_mix6_bf16.{cu,cpp}` | `rwkv7_tmix_mix6_bf16_v5` | `xx = shift(x)-x` và 6 mix `x_*` |
| `sow_tmix_kk_pre_bf16.{cu,cpp}` | `rwkv7_tmix_kk_pre_bf16_v5` | `kk = k*k_k`, chuẩn hoá L2 theo head, `k = k*(1+(a-1)*k_a)` |
| `sow_tmix_a_gate_bf16.{cu,cpp}` | `rwkv7_tmix_a_gate_bf16` | `a = sigmoid(a0 + (xa@a1)@a2)` |
| `sow_tmix_vres_gate_bf16.{cu,cpp}` | `rwkv7_tmix_vres_gate_bf16_v1` | `v = v + (v_first-v)*sigmoid(v0 + (xv@v1)@v2)` |
| `sow_tmix_lnx_rkvres_xg_bf16.{cu,cpp}` | `rwkv7_tmix_lnx_rkvres_xg_bf16_v1` | `ln_x` (GroupNorm) + số hạng `r_k` + `x*g` |
| `sow_cmix_bf16.{cu,cpp}` | `rwkv7_cmix_bf16_v5` | cả `SowChannelMix` |
| `sow_l2wrap_ce_bf16.{cu,cpp}` | `rwkv7_l2wrap_ce_bf16_v2` | `chunked_ce_loss` (CE + L2Wrap) |

## Kiểm chứng port: diff chỉ ra 4 khác biệt

```bash
cd 2.1/sow-math/kernels
UP=~/RWKV-LM/RWKV-v7/train_temp/cuda
diff $UP/rwkv7_tmix_mix6_bf16_v5.cu sow_tmix_mix6_bf16.cu
diff $UP/rwkv7_tmix_mix6_bf16_v5.cpp sow_tmix_mix6_bf16.cpp
```

Kết quả mong đợi: **chỉ** header comment ở đầu file + 4 khác biệt ở dưới. **Không còn dòng dtype nào**
(vì bản này là bf16 như upstream). Đây là kiểm chứng mạnh hơn hẳn bản fp16 cũ, nơi mỗi file còn phải
soát cả một loạt token `__half`/`__nv_bfloat16`.

## Bốn khác biệt CÓ CHỦ Ý (đều độc lập dtype)

1. **`atomic_add_float2()` dùng hai atomic thành phần** thay vì một `atomicAdd(float2*, float2)`.

   CUDA chỉ khai báo/định nghĩa overload `float2` cho **sm_90+**
   (`crt/sm_90_rt.h`: *“Requires compute capability 9.0 or higher”*). Repo này nhắm **sm_86 (RTX 3060)**,
   nơi file upstream **không biên dịch được**. Hai atomic thành phần là tương đương về mặt tích luỹ
   gradient (thứ duy nhất helper này phục vụ), giá là thêm một atomic 4 byte cho mỗi cặp. Log lỗi gốc:
   > `error: no instance of overloaded function "atomicAdd" matches the argument list / argument types are: (float2 *, float2)`

2. **Bỏ khối `PYBIND11_MODULE(TORCH_EXTENSION_NAME, ...)`** ở 3 file `.cpp`.

   Không cần module Python: mọi op đi qua `TORCH_LIBRARY`. Và buộc phải bỏ, vì `a_gate` với
   `vres_gate` cùng dùng nó mà ở đây chúng được biên dịch vào **một** extension — hai translation unit
   định nghĩa cùng `PyInit_<name>` là lỗi link trùng symbol.

3. **Thêm `TORCH_LIBRARY` cho `sow_l2wrap_ce_bf16`.**

   Upstream `rwkv7_l2wrap_ce_bf16_v2.cpp` chỉ lộ ra qua `PYBIND11_MODULE`; bỏ khối đó thì nó không
   còn đường gọi, nên kernel này (và chỉ nó) đổi cơ chế đăng ký sang `TORCH_LIBRARY` để dùng chung
   đường `torch.ops` với 7 kernel còn lại.

4. **Ba tensor mang fp32 thay vì bf16** — `y` (output của recurrence), `dy` (grad của nó), `act`
   (output của `relu(k)²` trong cmix); kéo theo `x`/`grad_x` của kernel `lnx` cũng fp32.

   Ở bản **fp16** đây là điều kiện sống còn: nhánh channel-mix sinh `relu(k)²` vượt trần fp16 (65.504)
   → `inf` → `nan`. Với **bf16** thì `relu(k)²` không tràn được nữa (exponent 8-bit như fp32), nên
   deviation này **không còn cần thiết về dải số** — giữ lại vì hai lý do: (a) giữ đúng **hợp đồng
   buffer** với nhánh fp32 (Python cấp `y`/`dy` fp32), để hai nhánh so được từng dòng; (b) bf16 chỉ có
   8 bit mantissa, phép **bình phương** làm mất thêm bit, nên để `act` ở fp32 rẻ hơn về sai số.

   | chỗ | upstream | ở đây | vì sao |
   |---|---|---|---|
   | `sow_recurrence_bf16`: `y_`, `dy_` | `bf*` (bf16) | `float*` | `y` là activation sau recurrence, chỉ đi vào GroupNorm (mà GroupNorm normalize) nên nới ra không đổi toán |
   | `sow_cmix_bf16`: `act` | bf16 | fp32 | `relu(k)²` là phép **bậc hai** duy nhất trong block; fp32 giữ bit cho phép bình phương |
   | `sow_tmix_lnx_rkvres_xg_bf16`: `x`, `grad_x` | bf16 | fp32 | để nhận `y` fp32; `xg` (sau GroupNorm) **vẫn bf16** vì đã được normalize |
   | `sow_cmix_bf16`: GEMM thứ hai (`act @ valueᵀ`) | bf16 | fp32 | hệ quả của `act` fp32; đo ~1 % thời gian bước |

   Giá phải trả: thêm ~0,5 GB VRAM (mỗi `[B,T,C]` fp32 thay vì 16-bit) và một GEMM fp32 mỗi block.

Tên hàm/kernel bên trong **cố ý giữ nguyên spelling upstream** để phép `diff` ở trên là một kiểm chứng
đọc được. Chỉ **tên library đăng ký** được đổi thành `sow_*_bf16`, vì `torch.ops.<name>` là symbol
toàn cục và không được trùng.

## Kernel là bf16-only; baseline fp32 nằm ở đâu?

7 kernel elementwise/CE **không có nhánh fp32** ở upstream (chúng là bf16-only), nên bản này cũng
bf16-only — và điều đó khiến `use_fused=True` **đòi dtype resolve ra bf16** (trainer tự tắt `use_fused`
nếu không). Nhánh fp32 để so sánh nằm ở:

- `../cuda/sow_recurrence_cuda.cu` — kernel recurrence fp32 (bản của `2.0/sow-math`, nguyên văn), dùng
  khi dtype resolve ra fp32; đây là đường **tái tạo chính xác số học của `sow-ternary`**;
- `use_fused=False` — đường eager PyTorch, để đo “giá của việc gộp kernel”.

Kernel recurrence giữ **cả hai** nhánh: `#ifdef _FP32_` (fp32) và mặc định (bf16).

## Build

Không build tay: `sow_math_train_fp32.py` ghi các file này vào `<out_dir>/cuda_src/` rồi
`torch.utils.cpp_extension.load(..., is_python_module=False)`. Cờ biên dịch:

```
-res-usage  -D_N_=64  -D_CHUNK_LEN_=16  --use_fast_math  -O3  -Xptxas -O3  --extra-device-vectorization
```

`_N_=64` là `head_size` (kernel recurrence dùng tên `_N_`, kernel fp32 cũ của repo dùng `_C_`).

8 kernel gộp thành **4 extension** (recurrence / tmix gồm 5 kernel / cmix / l2wrap_ce) để giảm số lần
nvcc: ~3 phút từ đầu, sau đó cache trong `<out_dir>/torch_ext`. Chỉ load cái mà cấu hình cần — với
`dtype=fp32, use_fused=False` (đúng cấu hình run T4) chỉ biên dịch **1** kernel fp32.

**Kaggle script kernel chỉ upload một file**, nên `sow_math_train_fp32.py` nhúng nguyên văn toàn bộ
source ở đây vào dict `EMBEDDED`. `kernels/` là **nguồn sự thật**; tái tạo bản nhúng bằng:

```bash
python3 ../scripts/embed_kernels.py           # ghi lại dict EMBEDDED
python3 ../scripts/embed_kernels.py --check   # báo stale (có trong test suite)
```
