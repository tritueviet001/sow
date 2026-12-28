# Quantize — cơ chế học từ llama.cpp `prism-v3` (Q2_0) và đường tối ưu cho sow-math

Tài liệu tham chiếu để **dùng lại**: nó (1) mổ cơ chế thêm một quant type mới trong llama.cpp,
(2) đối chiếu với quantize đang chạy trong repo này (b1.58 ternary), (3) liệt kê lever kèm công thức
và chi phí, (4) nói rõ cái nào **không** copy.

Nguồn:
- Diff [`master...PrismML-Eng:llama.cpp:prism-v3`](https://github.com/ggml-org/llama.cpp/compare/master...PrismML-Eng:llama.cpp:prism-v3) — 18 commit, 57 file, thêm `GGML_TYPE_Q2_0`.
- Code repo: [`sow_math_quant.py`](../sow_math_quant.py), [`sow_math_fp32_quant.py`](../sow_math_fp32_quant.py),
  [`sow_math_packed_io.py`](../sow_math_packed_io.py), [`sow_math_infer.py`](../sow_math_infer.py).
- Prior art cùng workstation: `son-of-wall/sow-ternary/sow_ternary_export.py` (2-bit lossless),
  `sow-cpp/kernels/rwkvcpp_cpu_repack.py` (repack cho CPU GEMV).

Quy ước như [`memory.html`](memory.html): **đo** = số đo thật, **suy** = tính tuyến tính từ số đo/spec.

---

## 1 · Cơ chế Q2_0 của bản fork

**Layout** (`ggml/src/ggml-common.h`):

```c
#define QK2_0 128
typedef struct { ggml_half d; uint8_t qs[QK2_0/4]; } block_q2_0;   // 34 B / 128 weight = 2.125 bpw
```

**Encode** (`quantize_row_q2_0_ref`):

```
d = amax(block)                            # 1 scale fp16 cho 128 phần tử, KHÔNG có min/zero-point
c = clamp(round(w/d), -1, +2) + 1          # lưu 2 bit {0,1,2,3}
w ≈ (c - 1) * d                            # lưới {-1, 0, +1, +2} × d
qs[j/4] |= c << ((j%4)*2)                  # 4 code/byte, little-endian
```

**Dot product** — đây là cái đáng học nhất. Activation quant về `Q8_0` (`vec_dot_type = GGML_TYPE_Q8_0`),
rồi biến offset −1 thành một phép trừ để được chạy trên chỉ thị int **unsigned × signed**:

```
Σ (c_i − 1) · qy_i  =  dpbusd(c, qy)  −  dpbusd(1, qy)
```

- AVX-512-VNNI: `pshufb` nhân bản mỗi byte 4 lần → nhân `{64,16,4,1}`, `>>6`, `&3` để tách 4 field 2-bit
  thành 4 byte int8 → **1 lệnh `dpbusd` cho 32 trọng số**.
- CUDA: `dp4a`, `VDR_Q2_0_Q8_1_MMVQ=1 / MMQ=4` (128 phần tử = 4 chunk 32).
- ARM: đường **repack** riêng (`block_q1_0x4`, gemv/gemm 4x4 / 4x8) — unpack một lần lúc load, vòng trong
  chỉ còn shuffle + dot.
- Accumulate **2 tầng, int ở trong fp ở ngoài**: `sumf += d0 * Σ_k(d1_k * sumi_k)`. Vòng trong không có
  một phép fp nào; scale fp16 chỉ được nhân ở rìa block.

`llama-quant.cpp` còn cho thấy **chính sách loại trừ** là một phần của format, không phải chi tiết phụ:
`MOSTLY_Q2_0` vẫn đẩy tensor 1D / tensor không chia hết về `Q4_K` (`tensor_type_fallback`), và
`TOKEN_EMBD → Q4_K`.

---

## 2 · Bốn thứ trong fork **không** được copy

| # | Anti-pattern | Hệ quả |
|---|---|---|
| 1 | `quantize_q2_0()` **bỏ hẳn `imatrix`/`quant_weights`**, chỉ round-to-nearest theo `amax` | Mất đúng cái làm quant thấp-bit dùng được ở bit thấp. Chất lượng thua Q2_K/IQ2_XXS cùng bpw. |
| 2 | `d = amax` nhưng lưới chỉ `{−1,0,+1,+2}`; vì `|w| ≤ amax` nên `round(w/d) ∈ {−1,0,1}` ⇒ **code 3 không bao giờ được sinh ra** | 1/4 trạng thái chết → thông tin thực = log₂3 = 1,585 bit trên trường 2 bit. Với `d=amax`, đa số trọng số (nhỏ hơn amax nhiều) round về 0 → block thưa một cách vô ích. |
| 3 | `dpbusd(ones, qy)` tính lại **cho từng block trọng số** | GEMV dùng lại cùng activation cho N dòng ra ⇒ Σqy đáng lẽ tính 1 lần rồi dùng cả nghìn lần. Đây là ~50% số lệnh int của vòng trong bị lãng phí. |
| 4 | `mmq-hopper-q1.cu` gate `sm_90a` và **từ chối Blackwell** | Không có ý nghĩa gì với phần cứng của repo này (T4 sm_75, RTX 3060 sm_86). Đường chạy được là `dp4a` (sm_61+) — kiểm lại INT8 Tensor Core bằng `deviceQuery` trước khi dựa vào số TOPS. |

Nhận xét công băng: **phần format của Q2_0 yếu, phần kernel của Q2_0 tốt.** Copy cơ chế dot/repack,
không copy cơ chế chọn scale.

---

## 3 · Hiện trạng sow-math

Công thức đang chạy (`sow_math_quant.py`, bản inline trong `sow_math_train_fp32.py`):

```
trọng số   s = mean(|W|)  (1 scale fp32 cho cả matrix)
           code = round(W/s).clamp(-1, +1)          # {-1, 0, +1}
           W_eff = code * s
activation absmax per-token int8:  sq = 127/max|X|
STE        x + (q(x) - x).detach()
```

Đóng gói (`sow_math_packed_io.py`) — 4 code/byte, little-endian, **đúng bit-layout của Q2_0**:

```python
_UNPACK_LUT = [0, +1, -1, 0]     # index = 2-bit pattern 0b00/01/10/11
```

Số liệu shape (L12/D768/V65536, **đo** ở [`BENCH.md:6`](../BENCH.md)):

| Nhóm | Param | % model | fp32 | định dạng 2-bit |
|---|---|---|---|---|
| Backbone ternary-eligible (12 × 6 × 768²) | 42.467.328 | 22,2 % (**suy**) | 169,87 MB | **10,62 MB** (16× nhỏ hơn) |
| `emb` + `head` (2 × 65536 × 768) | 100.663.296 | 52,7 % (**suy**) | 402,66 MB | fp16: 201,33 MB |
| còn lại (norms, decay, LoRA) | ~47,9 M → 191,08 M tổng | 25,1 % | | nhỏ |

Sức khỏe lưới (**đo**, [`BENCH.md:100`](../BENCH.md)): `−1 = 33,20 % · 0 = 33,64 % · +1 = 33,16 %`.
Đối chiếu **suy**: với `s = mean|W|` ngưỡng zero là `|w| < 0,5s`; trọng số Gaussian cho
`P(0) = 2Φ(0,399) − 1 = 31,0 %`, Laplace cho `39,4 %`. Đo 33,6 % ⇒ đuôi nặng hơn Gaussian một chút,
và lưới đang cân đối (đây là điểm `mean|W|` **thắng** `amax` của Q2_0 — xem §2 lỗi 2).

**Ba phát hiện khi đặt cạnh Q2_0:**

1. **Cùng một lỗi "code chết".** `0b11` không được `pack_codes` sinh ra, và LUT còn ánh xạ `0b11 → 0`
   trùng với `0b00`. Format 2 bit đang chở 3 trạng thái = 1,585 bit ⇒ **20,8 % mã chết**, y hệt defect
   của Q2_0.
2. **Lưới của ta tốt hơn lưới Q2_0 cho int8 GEMM.** `0b01 → +1`, `0b10 → −1` là dạng **hai bit-plane**
   (mask dương / mask âm), giá trị đã là signed ⇒ `dp4a`/`sdot`/`VPDPWSSD` ăn trực tiếp, **không cần**
   phép trừ zero-point mà Q2_0 bắt buộc phải làm. Đây là thứ ta đang có và Q2_0 không có — đừng đổi nó
   sang lưới `c−1` chỉ để "giống llama.cpp".
3. **Scale quá thô so với Q2_0.** 1 scale fp32 cho cả matrix 768×768 (589.824 phần tử) so với 1/128
   của Q2_0. Thay đổi độ hạt **là đổi kelas model**, vì đây là QAT: bỏ ternary thì master thô chấm
   **0/500** ([`BENCH.md:103`](../BENCH.md)) ⇒ model *chính là* đường forward ternary. Không được "sửa"
   lúc export — phải sửa lúc train rồi đo lại.

---

## 4 · Ngân sách byte cho một token decode — quant có phải cổ chai không?

Cột suy trên spec bandwidth (T4 320 GB/s, RTX 3060 360 GB/s), batch 1, `emb` là **gather 1 dòng**
(nên chỉ ~3 KB, không phải 201 MB — [`sow_math_infer.py:161`](../sow_math_infer.py)), `head` là
matmul dense (`sow_math_infer.py:172`, đang fp32):

| Cấu hình | byte/token T4 | trần tok/s (T4) | trần tok/s (3060) |
|---|---|---|---|
| fp32 dense như hiện tại | 563,0 MB | 568 | 639 |
| + backbone 2-bit | 403,8 MB | 792 | 892 |
| + `head` fp16 | 303,1 MB | 1.056 | 1.188 |
| + `head` int8 | 252,8 MB | 1.266 | 1.424 |

Đọc bảng: **riêng `head` (201,33 MB) đã to hơn cả backbone cộng lại ở fp32 (169,87 MB)** — mà nó thì
không nằm trong kế hoạch ternary nào cả. Packing backbone cắt được 159 MB/token, quant `head` xuống
fp16 cắt thêm 101 MB — hai đòn gần như ngang nhau.
Packing backbone 2-bit chỉ dịch trần từ 568 → 792 tok/s, trong khi trần của riêng `head` fp32 đã ở
~1.600 tok/s. Kết luận trung thực:

> Ở 191 M param, quantize **không phải** là thứ đang giữ tốc độ decode — chưa có số đo `tok/s` suy ra
> là eager/launch-bound chứ không bandwidth-bound. Thứ quantize mua ở scale này là **kích thước file**
> và **VRAM/batch**. Đừng cam kết tốc độ trước khi đo mục 8, arm E0.

Quyết định đúng/sai bằng một phép đo: `t_traffic = byte_token / BW`; packing chỉ đáng làm *vì tốc độ*
khi `t_traffic` so được với `t_overhead` (launch + Python loop, đo bằng 100 token).

---

## 5 · Lever chất lượng

Ưu tiên theo (tác động × độ rẻ), không theo độ hay.

| | Lever | Cơ chế | Giá phải trả | Cần retrain? |
|---|---|---|---|---|
| **Q1** | `head` + `emb` ra khỏi fp32 | `head` → int8 per-row absmax (`d1` nhân ngoài, đúng kiểu Q8_0), `emb` → fp16/Q4_K. Đây chính xác là tiền lệ `TOKEN_EMBD → Q4_K` của fork. | `head` 201→50 MB; chất lượng thường giữ được ở int8 | Không — chỉ đổi storage/inference, nhưng **phải** chấm lại 500 |
| **Q2** | Tận dụng code thứ 4 **hoặc** bỏ 20,8 % mã chết | (a) pack 3 trạng thái: 5 trit/byte (3⁵=243 ≤ 256) ⇒ **1,6 bpw**, payload 10,62 → 8,49 MB; (b) lên lưới 4 mức (quaternary) `{-1,5;-0,5;+0,5;+1,5}s` | (a) bỏ được bit nhưng unpack thành `divmod`/LUT 243, mất tính "shift+mask" và mất tương thích layout Q2_0; (b) 2 bpw đầy đủ 4 mức | (a) Không (chỉ đổi codec, cùng tập giá trị). (b) **Có** |
| **Q3** | Tìm scale tối ưu thay vì `mean` cứng đét | Với `s` cố định thì round-to-nearest đã tối ưu **từng phần tử**, kể cả có trọng số — nên lever thật là search **joint (s, ngưỡng clamp)**: quét `s = k·mean|W|`, `k ∈ [0,8; 1,6]`, minimise `Σ mᵢ(wᵢ − s·round(wᵢ/s))²` (`mᵢ` = imatrix) | ~20 vòng lặp vector trên mỗi matrix, một lần ở export | Không nếu chỉ export; **có** nếu muốn STE nhất quán |
| **Q4** | Độ hạt scale: per-matrix → per-block | Q2_0 dùng 1/128. `+16 bit / 128 weight` = **+0,125 bpw** (2,0 → 2,125, payload +6,25 %). Cho scale thích ứng biên độ theo vùng của matrix | +0,125 bpw ⇒ +9,2 KB/matrix (589.824/128 block × 2 B scale) | **Có** — đây là đổi kelas QAT |
| **Q5** | Kiểm tra skew trước khi giả sử đối xứng | Q2_0 không có `min` ⇒ lưới đối xứng. Đo `mean(W)/mean|W|` từng matrix; nếu lệch đáng kể thì cần `(scale, min)` kiểu Q4_1 (+1 byte/block) | 1 phép đo | tuỳ |
| **Q6** | Mixed precision theo độ nhạy | Fork bump `attention.wv`, layer chót, `TOKEN_EMBD`. Arm rẻ: giữ `blocks.0.att.key` + `blocks.11.ffn.value` ở 4 bit, còn lại ternary | +~0,19 MB/matrix (0,15 → 0,33 MB ở Q4_K; fp16 là 1,18 MB) | Không, nhưng phải chấm lại |

**Q3 là cái nên làm trước**: nó là đúng chỗ fork làm ẩu (§2 lỗi 1), nó không đổi format, không cần retrain,
và nó trực tiếp điều khiển số đo sức khỏe lưới (`% zero`) — `k` lên thì thưa hơn và nhanh hơn, `k` xuống
thì MSE thấp hơn. Vẽ được đường cong `k → (MSE, %zero, exact-match)` là có ngay quyết định.

---

## 6 · Lever hiệu năng / cơ chế kernel

| | Lever | Cơ chế | Ghi chú |
|---|---|---|---|
| **P1** | Bỏ fake-quant ở đường **inference** | `TernaryLinearFn` đang materialise `w_eff = code*scale` bằng fp ⇒ đọc 169,87 MB cho backbone mỗi pass. Đường packed: đọc 10,62 MB, unpack `int8`, dot int, nhân 2 scale ở rìa. `_UNPACK_LUT` signed sẵn ⇒ không cần sửa zero-point (§3.2) | Đây là chỗ 16× nằm, nhưng chỉ thành tốc độ nếu §4 nói traffic là ràng buộc |
| **P2** | **Repack một lần lúc load** | Q2_0/ARM repack thành tile `block_q1_0x4`; vòng trong còn `load + shuffle + dot`. `sow-cpp/kernels/rwkvcpp_cpu_repack.py` là prior art đã có trong workstation | Chi phí O(size) một lần, ~0 lúc chạy. Bắt buộc nếu mục tiêu là CPU/edge |
| **P3** | Amortise `Σqy` | Với `dpbusd(u8,s8)`: `dot(c−1,qy) = dpbusd(c,qy) − Σqy`. `Σqy` tính **1 lần per activation block**, dùng cho mọi dòng trọng số. ISA signed (`sdot`, `VPDPWSSD`, `dp4a`) thì **không cần** hiệu số này | §2 lỗi 3 |
| **P4** | Accumulate int, scale fp ra ngoài | `sumf += d0 * Σ(d1 * sumi)` — không phép fp nào trong vòng trong | giữ nguyên tắc "chỉ thị quyết định边界 ở fp32" của repo |
| **P5** | Tách decode/prefill | llama.cpp có MMVQ (memory-bound) và MMQ/wgmma (compute-bound) riêng. sm_75/sm_86 không có wgmma → chỉ `dp4a`; đừng port đường hopper | |
| **P6** | `code` chỉ đổi khi optimizer ghi master | `_CODE_CACHE` keyed `(data_ptr, _version)` + clear mỗi step — đã đúng, và là cùng nguyên lý với "quantize một lần per step" | không bỏ: grad-checkpoint recompute sẽ quantize 2 lần/step |
| **P7** | Không hẹp hoá chỗ quyết định | `round(w/s)` chạy fp32, chỉ **kết quả** mới hẹp. Commit `fix: fp32_to_fp16 saturates finite overflow to inf` của fork là lời nhắc cùng loại | đã đúng trong repo, giữ |

---

## 7 · Checklist nối một quant type mới (rút từ diff, để dùng lại)

Thứ tự dependency — thiếu một dòng là fail âm thầm (type không có kernel → rơi về scalar, hoặc loader
từ chối file):

| Lớp | File | Phải có |
|---|---|---|
| Loại | `ggml/include/ggml.h` | `GGML_TYPE_X`, **tăng `GGML_TYPE_COUNT`**, `GGML_FTYPE_MOSTLY_X` |
| Layout | `ggml/src/ggml-common.h` | `block_x`, `QK/QI/QR`, `static_assert` size = `blck_size*bpw/8` (không padding) |
| Thuật toán | `ggml-quants.{c,h}` | `quantize_row_x_ref` (deterministic), `dequantize_row_x`, `quantize_x`, `case` trong `ggml_validate_row_data` |
| CPU glue | `ggml-cpu/quants.{c,h}`, **`arch-fallback.h`** | `from_float`, `ggml_vec_dot_x_q8_0_generic` + alias cho **mọi** arch (x86/arm/ppc/riscv/loongarch/wasm/s390x) |
| SIMD | `ggml-cpu/arch/{x86,arm}/quants.c`, `repack.{cpp,h}` | dot SIMD + (tuỳ) kernel repack |
| Traits | `ggml-cpu/ggml-cpu.c` | `type_traits_cpu`: `from_float`, `vec_dot`, `vec_dot_type`, `nrows` |
| Ops | `ggml-cpu/ops.cpp` | thêm `case` vào switch **từng op**: `add, add1, acc, out_prod, set, get_rows, clamp` |
| ggml core | `ggml.c` | `type_traits` (name/blck_size/type_size/is_quantized/to_float/from_float_ref), `ggml_ftype_to_ggml_type`, `ggml_quantize_chunk` |
| CUDA | `vecdotq.cuh` (VDR + `vec_dot`), `mmq.cuh/.cu`, `mmvq.cu`, `dequantize.cuh`, `convert.cu`, `getrows.cu`, `ggml-cuda.cu`, `CMakeLists.txt`, `template-instances/mmq-instance-x.cu` (+ `generate_cu_files.py`) | |
| Metal | `ggml-metal.metal`, `ggml-metal-{device.cpp,.m,impl.h,ops.cpp}` | |
| Vulkan | `vulkan-shaders/{types.glsl, dequant_funcs.glsl, dequant_x.comp, copy_to_quant.comp, mul_mm_funcs.glsl}`, `ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp` | |
| Python | `gguf-py/gguf/constants.py`: enum **+ `BLOCK_M_SIZES` `(blck, row_size)`**, `gguf-py/gguf/quants.py`, `conversion/base.py` | thiếu `BLOCK_M_SIZES` là gguf-py tính sai row size |
| llama | `include/llama.h`, `src/llama-quant.cpp` (`llama_ftype_get_default_type`, `tensor_type_fallback`, rule per category), `llama-model-loader.cpp`, `tools/quantize/quantize.cpp` | |
| Test | `tests/test-backend-ops.cpp`; `tests/test-vulkan-q2_0-shader-sim.cpp` của fork (959 dòng) mô phỏng shader GLSL để test **offline, không cần GPU** | |

Bất biến phải giữ: `blck_size` chia hết cho `QR·n` và cho `QK8_0` phía activation (Q2_0: 128 = 4×32 ⇒
đúng 4 block Q8_0 mỗi block trọng số).

---

## 8 · Kế hoạch đo (arm + lệnh thật)

Không có số trong mục này là **số chưa đo** — đừng trích dẫn nó ở đâu khác.

| Arm | Làm gì | Chỉ số ghi ra |
|---|---|---|
| **E0** | `sow_math_infer.py` sinh 200 token, `time.perf_counter` quanh loop, on T4 và 3060 | `ms/token` **đo**, so với trần §4 **suy** → trả lời "traffic hay launch ràng buộc" |
| **E1** | Q3: quét `k·mean|W|`, `k ∈ [0,8;1,6]` | MSE per matrix, `%zero`, exact-match `/500` |
| **E2** | Q1: `head` int8 per-row + `emb` fp16 (export path, `load_any()` tự nhận diện) | `exact-match/500`, size file, `ms/token` |
| **E3** | Q2(a): codec 5-trit/byte cho cùng tập giá trị | `exact-match/500` **phải bằng** E-old (đây là test codec, không test chất lượng), payload MB |
| **E4** | P1+P2: `int8 dot` trên codes đã repack, thay cho `xq @ w_eff.t()` | `ms/token`, peak VRAM |
| **E5** | Q4: scale per-block **trong QAT** (đổi 1 biến, đúng kiểu 3 nhánh của README) | loss curve, `exact-match/500` |

Lệnh chấm điểm (harness sẵn có):

```bash
python3 sow_math_eval.py --weights <ckpt> --test eval_data/ADD_en_base_test.jsonl --limit 500
```

Cảnh báo của chính repo, áp dụng cho mọi arm có đổi format
([`sow_math_packed_io.py`](../sow_math_packed_io.py) docstring): trainer hiện là **dense**, nên packing
checkpoint của nó là *post-hoc quantization experiment*, không phải lossless re-encoding —
**phải đo lại exact-match trước khi tin kết quả**.

---

## 9 · Công thức đã hiệu chuẩn — để tự tính cho shape khác

```
backbone_params = n_layer · 6 · D²                        # att r/k/v/o + ffn k/v
payload_2bit    = backbone_params · 2/8                   # + 1 scale fp32 mỗi matrix
payload_2.125   = backbone_params · 2.125/8               # block 128 + scale fp16 (Q2_0)
payload_1.6     = backbone_params · 1.6/8                 # 5 trit/byte, 3^5 = 243 ≤ 256

trần tok/s  ≈ BW_Byte_s / byte_mỗi_token                 # batch 1, emb = 1 dòng gather
P(zero)     = P(|w| < 0.5 · mean|w|)                      # 31,0 % Gaussian · 39,4 % Laplace · 33,6 % ĐO
mã chết     = 1 − log2(#trạng thái dùng được)/bpw         # ternary 2 bit: 20,8 %
```
