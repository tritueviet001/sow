# sow-math — dense fp32 trên `ADD_base_8M`

Trainer fp32 thuần cho task số học `ADD_base_8M`, đổi tên từ `sow-match` (cùng code, cùng data,
cùng model). Model **L12/D768/V65536 = 191.084.544 param**, `nn.Linear` dense — không ternary/BitNet.

Toán học của model **giữ nguyên bit-for-bit**; khác biệt chỉ nằm ở harness và ở tên. So với trainer
world-v3 gốc:

| | worldv3 | sow-math |
|---|---|---|
| `grad_cp` | hardcode `True` | cờ CFG, default **`False`** (bỏ recompute, +~16% kt/s đo trên P100) |
| `micro_bsz` | 16 | **12** (đo VRAM lại cho model dense, xem dưới) |
| `warmup_steps` | 200 (×8.192 tok) | **267** (×6.144 tok = vẫn 1,64M token warmup) |
| `bench_bsz=` | không có | sweep `micro_bsz` × `grad_cp` bằng **step train thật** rồi exit |
| `plan=` | không có | planner ngân sách VRAM, fit từ 6 điểm đo thật (không cần GPU) |
| data | `world-v3_subsample_1m.bin` | `data_pkg/math_add8m.bin` |
| eval | loss | **exact-match** (`sow_math_eval.py`), tách in-range / extrapolation |

## Dataset

| | |
|---|---|
| Nguồn | [`shoumenchougou/RWKV-7-Arithmetic`](https://huggingface.co/datasets/shoumenchougou/RWKV-7-Arithmetic) → `train_data/ADD_base_8M.jsonl` |
| Nội dung | `{"text": "User: -999 + -999 = ?\n\nAssistant: -1998"}` — **chữ số thuần**, template cố định, chỉ `+` và `-` |
| Không gian | **vét hết** mọi cặp (a,b) ∈ [−999, 999]² × {+, −} = 1999² × 2 = **7.992.002** ⇒ đúng số dòng, không dòng nào lặp |
| Byte | **418.977.396 B**, sha256 `8526b084edbbb922d456af4f9919beae5f7407c0b5d3e8d4860916649131e77c` |
| Sau tokenize | **145.479.034 token** uint16 (18,2 tok/doc) → `data_pkg/math_add8m.bin` (290.958.068 B) |
| Thứ tự file | **xếp theo thứ tự toán hạng** (−999+−999, −999−−999, −999+−998, …) ⇒ **bắt buộc shuffle** |

### Lấy dataset — `sow_math_data.py`

```bash
python3 sow_math_data.py download   # tải bản canonical (tritueviet/sow-math, fallback repo gốc)
python3 sow_math_data.py gen        # hoặc tự sinh lại y hệt từ generator gốc
python3 sow_math_data.py tokenize   # jsonl -> data_pkg/math_add8m.bin (Rust, fallback Python)
python3 sow_math_data.py verify     # sha256 + đếm dòng + tính lại từng đáp án
python3 sow_math_data.py upload     # đẩy raw/ + data_pkg/ + eval_data/ lên tritueviet/sow-math (private)
```

`gen` là bản port trung thành cell 1 của `make_data_v2.ipynb` trong repo gốc (cùng thứ tự vòng lặp
a tăng / b tăng / `+` trước `-`, cùng f-string, cùng `json.dumps(..., ensure_ascii=False)`), và nó
**tái tạo đúng byte-for-byte**: 7.992.002 dòng / 418.977.396 B / sha256 `8526b084…` trong **27 s**.

> **Vì sao `gen` ghi `\r\n`:** bản publish trên Hub kết thúc mỗi dòng bằng CRLF, nên chỉ khi ghi CRLF
> thì sha256 mới khớp và `verify` mới là một phép kiểm cứng. Dấu xuống dòng đó **không** tới model —
> cả hai tokenizer đều cắt theo `\n` rồi `json.loads` từng dòng, nên LF và CRLF tokenize y hệt nhau.

`verify` không chỉ so hash: nó parse **cả 7.992.002 dòng** và tính lại `a±b` cho từng dòng (~24 s),
nên nó vẫn bắt được generator sai kể cả khi byte khác.

### Tokenize — `json2bin` bản Rust (fork trong `json2bin/` ở gốc repo)

```bash
python3 sow_math_data.py tokenize          # Rust, ~4,5 s
python3 sow_math_data.py tokenize --python # đường Python cũ, ~43 s
```

Dùng [cahya-wirawan/json2bin](https://github.com/cahya-wirawan/json2bin) v0.3.0, vendored vào
`json2bin/` (gốc repo) và **patch 4 thứ + sửa 2 bug** (chi tiết trong `json2bin/README.md`):

| sửa | vì sao |
|---|---|
| `--vocab tokenizer/sow_vocab.txt` | upstream hardcode vocab nằm trong crate, không pin được |
| `--doc-suffix "\n\n"` (mặc định) | `sow_math_prepare.py` nối `"\n\n"` trước khi tokenize; thiếu nó thì mỗi doc hụt đúng 1 token và `.bin` không còn khớp corpus đã train |
| `--shuffle-seed 42` (mặc định) | **bắt buộc với bộ này** — upstream không có shuffle |
| **BUG** `--output-dir` | thread ghi part file vào thư mục của *input* còn bước merge đọc từ `-o` ⇒ panic `No such file or directory` |
| **BUG** ranh giới thread | mỗi thread luôn vứt bỏ dòng nó đáp xuống sau khi skip. Khi ranh giới rơi **đúng vào đầu dòng**, dòng đó bị thread dưới vứt và thread trên không nhận ⇒ **mất 1 document**. Repro: 8 dòng × 32 byte, `-t 4` chỉ giữ 5/8 document |
| **PERF** `memmap2` | emit bản shuffle đọc doc theo thứ tự ngẫu nhiên; `seek`+`read` tốn 1 syscall/doc = **358 s**, mmap còn **4,7 s** |

Kiểm chứng (đã chạy thật, `ADD_base_8M` 7.992.002 doc):

| | thời gian | kết quả |
|---|---|---|
| `sow_math_prepare.py` (15 tiến trình) | 41,5 s | 290.958.068 B, 145.479.034 token |
| json2bin `--shuffle-seed 0` | **0,93 s** | **byte-identical** với Python (sha256 `7d1da3df…`) |
| json2bin `--shuffle-seed 42` | **4,5 s** | cùng token count + **cùng multiset document** (crc32) + cùng doc-length multiset |

Số token là 145.479.034 với **mọi** số thread từ 1 tới 16. `data_pkg/math_add8m.bin` hiện tại là bản
Rust (seed 42); so với bản numpy trước đó thì **cùng document set, same token count** — chỉ khác RNG
nên thứ tự khác, và cả hai đều decorrelate (0/7.992.001 cặp doc liền nhau trùng toán hạng đầu).

Vì sao shuffle không phải tuỳ chọn: một window train 512 token gói ~28 doc liền nhau, không shuffle
thì cả window là ~28 bài gần y hệt nhau (cùng toán hạng đầu) ⇒ gradient tương quan cực cao.

Build lại tool (chỉ cần khi sửa `../../json2bin/src/main.rs`):

```bash
cd ../../json2bin && cargo build --release   # hoặc: cargo install --path .
```

## Model — 191M, và trần thật của 16 GB fp32

`plan=True` in ra toàn bộ đường đánh đổi shape/VRAM/thời gian (không cần GPU, không cần data):

```bash
python3 sow_math_train.py --plan True
```

Mọi con số dưới đây đến từ một fit bình phương nhỏ nhất trên **6 điểm đo thật** của P100
(L12/D768, ctx 512, forward + chunked CE + backward + clip + AdamW), khớp lại cả 6 điểm trong ±0,12 GB:

```
grad_cp=False   peak(bsz) = 4,797 + 0,8450 × bsz  GB     (bsz 8/10/12 → 11,44 / 13,48 / 14,82)
grad_cp=True    peak(bsz) = 4,720 + 0,0250 × bsz  GB     (bsz 8/10/12 →  4,92 /  4,97 /  5,02)
```

Trừ đi state AdamW fp32 (16 B × 191.084.544 = 3,057 GB) thì hai intercept còn lại cùng một khoản
1,74 GB không phụ thuộc batch, và hai slope trở thành số hạng activation:

```
peak = 1,74 GB + 16·P/1e9 + alpha(grad_cp) · L·B·T·C
alpha(False) = 1,7908e-7 GB    alpha(True) = 5,2982e-9 GB    (rẻ hơn 33,8 lần)
```

**Điều quan trọng nhất:** AdamW fp32 giữ **16 byte/param** (weight 4 + grad 4 + exp_avg 4 +
exp_avg_sq 4), nên số param bị chặn quanh `(15 − 1,74) GB / 16 B ≈ 829M` **bất kể shape nào**. Shape
chỉ quyết định phần còn lại bị activation ăn bao nhiêu và một epoch tốn bao lâu. Muốn chạm trần thì
**bắt buộc** `grad_cp=True` — recompute mới là thứ giải phóng ~10 GB mà tham số ngồi vào.

Bảng ở `micro_bsz=12`, `ctx=512`, ngân sách 15 GB (`h/epoch` = 6·P·145,48M token ÷ 6,45 TFLOPS, tức
69,4% peak fp32 9,3 TFLOPS của P100 — **hiệu suất này đo được, không giả định**):

| `grad_cp` | `n_embd` | `n_layer` | params | static | act | peak | h/epoch | phiên |
|---|---|---|---|---|---|---|---|---|
| **False** | 768 | **12** | **191M** | 3,06G | 10,14G | **14,94G** | **7,2h** | **1** |
| False | 640 | 15 | 163M | 2,61G | 10,56G | 14,92G | 6,1h | 1 |
| False | 1280 | 6 | 293M | 4,68G | 8,45G | 14,87G | 11,0h | 2 |
| False | 2048 | 2 | 374M | 5,98G | 4,51G | 12,22G | 14,0h | 2 |
| True | 1280 | 28 | 751M | 12,02G | 1,17G | 14,92G | 28,2h | 4 |
| True | 1536 | 19 | **766M** | 12,26G | 0,95G | 14,95G | 28,8h | 4 |
| True | 2048 | 9 | 742M | 11,87G | 0,60G | 14,21G | 27,9h | 4 |

Đọc bảng này:

- **Trần ~830M nhưng phải trả giá:** ~766M là shape cao nhất còn dùng được, và nó tốn **28,8 h/epoch
  = 4 phiên Kaggle**, tức gần trọn quota 30 h/tuần/account. `grad_cp=True` còn ăn −11…−14% kt/s.
- **Tắt `grad_cp` thì trần tụt xuống ~300M**, vì activation phình theo `L·B·T·C`: ở bsz12 nó ăn
  10,14 GB, gấp 3,3 lần tổng tham số của model 191M.
- **Nên mặc định vẫn là 191M**: task này đã giải xong ở 191M (xem *Đánh giá*), và 191M chạy gọn trong
  **1 phiên 7,2 h**. Lên 766M là 4 phiên đổi lấy **0 điểm** — bottleneck thật của bộ này là *data*,
  không phải *size*. Planner ở lại trong code để cái trần đó vẫn nhìn thấy được, không phải để khuyến
  khích chạm vào.

Peak VRAM **tất định** (shape cố định, không padding động; bench chạy đúng training step thật gồm cả
AdamW nên Adam state đã materialize): không OOM trong 25 step đầu thì không OOM ở giờ thứ 8.

## Chọn `micro_bsz` / `grad_cp` — đo thật trên P100

Bảng đo gốc (Tesla P100-PCIE-16GB, 2026-07-26), `bench_bsz` chạy đúng training step thật:

```bash
python3 scripts/push_kernel.py --account 1 --slug sow-math-bench \
    --dataset tritueviet/sow-math-add8m-data \
    smoke=True bench_bsz=8,10,12 bench_grad_cp=0,1 bench_steps=20 resume=none
```

| `grad_cp` | `micro_bsz` | token/step | kt/s | Δ | peak VRAM | token/phiên 8h |
|---|---|---|---|---|---|---|
| 0 | 8 | 4.096 | 5,43 | — | 11,44 GB | 156M |
| 0 | 10 | 5.120 | 5,49 | +1,0% | 13,48 GB | 158M |
| 0 | **12** | **6.144** | **5,64** | **+3,9%** | **14,82 GB** | **163M** |
| 1 | 8 | 4.096 | 4,68 | −13,8% | 4,92 GB | 135M |
| 1 | 10 | 5.120 | 4,71 | −13,2% | 4,97 GB | 136M |
| 1 | 12 | 6.144 | 4,85 | −10,8% | 5,02 GB | 140M |

**Mặc định = `micro_bsz=12`, `grad_cp=False`**: 14,82 GB đo thật, planner dự đoán 14,94 GB, còn
~1,2 GB đệm trên card 16 GB. Ngoài +3,9% throughput, bsz12 cho 6.144 token/step — gần mốc 8.192 mà
`lr_init=6e-4` được tune cho, hơn là 4.096 của bsz8. `grad_cp=True` ăn ~5 GB ở mọi batch ⇒ fallback
cho GPU nhỏ, giá là −11…−14%. Chi phí recompute của `grad_cp` trên P100 = **+16%** (5,43 vs 4,68 @bsz8).

Đo lại trên chính máy bạn trước một run dài:

```bash
python3 sow_math_train.py --smoke True --bench_bsz 8,10,12 --bench_grad_cp 0,1 --bench_steps 30 \
    --resume none --out_dir ./out_bench --data_file data_pkg/math_add8m.bin
```

## Ngân sách token & số phiên

| | |
|---|---|
| 1 epoch | **145.479.034 token** (mỗi bài số học được thấy **đúng 1 lần**) |
| Số step @bsz12 | 145.479.034 / 6.144 = **23.679 step** (dừng ở 145.483.776 token, dư 1 step) |
| Thời gian @5,64 kt/s (đo thật) | **7,16 h = 430 phút** ⇒ 1 phiên, còn ~70 phút đệm dưới `time_budget_min=500` |

⚠️ **`exit_tokens` là TỔNG tích luỹ qua các phiên resume, không phải per-phiên**: `lr_at()` tính
cosine theo `tokens_seen` cộng dồn. Muốn 2 epoch thì phải đặt `exit_tokens=290958068` **ngay từ
phiên đầu**; đặt 1 epoch rồi nối phiên 2 thì cosine đã đóng chu kỳ, lr chạm đáy `6e-5` và phiên sau
gần như không học thêm. Vì **1 epoch = 100% data mới**, 1 epoch là mốc mặc định hợp lý.

Nếu phiên 1 hết 500 phút **trước khi** chạm `exit_tokens` thì chỉ cần nối một phiên ngắn nữa
(`resume` tự tìm ckpt trong `/kaggle/input/**/ckpt_latest.pt`); vì `exit_tokens` đã đặt bằng tổng
ngân sách nên cosine vẫn giảm đúng nhịp xuyên phiên.

## Chạy

```bash
# 0) smoke local (GPU nào cũng được; 3060 12GB thì phải hạ bsz)
python3 sow_math_train.py --smoke True --smoke_steps 60 --micro_bsz 4 --grad_cp False \
    --resume none --out_dir ./out_smoke --data_file data_pkg/math_add8m.bin

# 1) planner — không cần GPU, chỉ in bảng trần 16GB
python3 sow_math_train.py --plan True

# 2) bench trên P100 (~6 phút) rồi smoke 200 step (~7 phút)
python3 scripts/push_kernel.py --account 1 --slug sow-math-bench \
    --dataset tritueviet/sow-math-add8m-data \
    smoke=True bench_bsz=8,10,12 bench_grad_cp=0,1 bench_steps=20 resume=none

# 3) full run 1 epoch, tự đóng cosine trong 1 phiên
python3 scripts/push_kernel.py --account 1 --slug sow-math-add8m \
    --dataset tritueviet/sow-math-add8m-data \
    smoke=False micro_bsz=12 warmup_steps=267 time_budget_min=500 exit_tokens=145479034 resume=none

# 4) theo dõi / tải kết quả
python3 scripts/kg.py --account 1 status <owner>/sow-math-add8m
python3 scripts/kg.py --account 1 watch  <owner>/sow-math-add8m --interval 300
python3 scripts/kg.py --account 1 output <owner>/sow-math-add8m -o kernel_out_math
```

`<owner>` = `python3 scripts/kg.py --account N whoami` (1=`tritueviet`). Dataset private **không share
được giữa các account** qua API — mỗi account cần bản upload riêng.

Log kernel **không xem được lúc đang chạy** (`output`/`log` trả 404 tới khi complete) — giữa phiên
chỉ theo dõi được qua `status` + `timeUsed` của quota tăng đều. Quota: 30 h/tuần/account.

## Đánh giá — exact-match, không phải loss

Loss là thước đo tệ cho task này: phần lớn entropy nằm ở **đề bài** (toán hạng ngẫu nhiên, không thể
đoán), chỉ có đáp án là phần học được.

```bash
python3 sow_math_eval.py --weights kernel_out_math/sow-math-final.pth \
    --test eval_data/ADD_base_test.jsonl --limit 500
python3 sow_math_eval.py --weights kernel_out_math/sow-math-final.pth \
    --test eval_data/bucket_1digit.jsonl
python3 sow_math_chat.py --weights kernel_out_math/sow-math-final.pth --prompt "561 - -432 = ?" --greedy
```

**`ADD_base_test.jsonl` không cùng phân phối với train** — đã đo: **382/500 = 76,4% câu có toán hạng
ngoài ±999** (tới ±1998), tức phần lớn test set là **extrapolation** ra ngoài không gian mà
`ADD_base_8M` vét. Nên `sow_math_eval.py` in điểm tách hai nhóm:

```
=== exact-match 118/500 = 23.60% | 1576 gen tok in 130s (12.1 tok/s)
===   operands within +-999 (seen in ADD_base_8M): 118/118 = 100.00%
===   operand beyond +-999 (extrapolation):          0/382 =   0.00%
```

Nhóm in-range đo **recall của fact đã thấy**, nhóm extrapolation đo **generalize thật**. Số tổng
23,60% trộn hai thứ (chỉ phản ánh tỉ lệ 118/382 của test set), đừng đọc một mình.

Kiểu sai khi extrapolate là **ăn cụt chữ số**, không phải lệch nhỏ: `1894 - -1720 = ?` → `55` (đúng
`3614`), `-1968 + -1933 = ?` → `-41` (đúng `-3901`). Model không có khái niệm số 4 chữ số nên nó ép
output về khuôn độ dài đã quen.

### 100% in-range là con số **lạc quan** — độ chính xác giảm theo độ dài toán hạng

`ADD_base_test` gần như toàn toán hạng 3 chữ số. Đo lại bằng bộ tự sinh 60 mẫu/bucket
(`eval_data/bucket_{1,2,3}digit.jsonl`, seed 0, dấu ngẫu nhiên, toàn bộ in-range):

| toán hạng | exact-match | tỉ lệ trong `ADD_base_8M` |
|---|---|---|
| 3 chữ số | **60/60 = 100,00%** | ~81% giá trị (1.800/1.999) |
| 2 chữ số | 57/60 = 95,00% | ~9% (180/1.999) |
| 1 chữ số | **44/60 = 73,33%** | ~1% (19/1.999) ⇒ cặp 1-chữ-số ≈ **0,009%** của 8M dòng |

Sai ở bucket 1 chữ số là kiểu **thừa/thiếu một chữ số hoặc sai dấu**: `2 + 9` → 12 (đúng 11),
`-4 - 1` → −15 (đúng −5), `7 + -5` → −2 (đúng 2).

⇒ **Vét hết không gian không đồng nghĩa phủ đều.** Cả 7.992.002 cặp đều được thấy đúng 1 lần, nhưng
vì space sinh theo tích Descartes nên số ngắn hiếm theo bình phương. Model học được *thuật toán cộng
cho số 3 chữ số*, chứ không học *phép cộng*.

`ADD_en_base_test.jsonl` (đề viết bằng chữ) là **out-of-domain hoàn toàn** — **0/500**, dự kiến,
không phải bug. Nó còn bị nhiễu khuôn nặng: chữ số fullwidth (`８６`), dính liền (`473-985EQUALS?`),
random case, `EQUALS`/`WHAT` thay `= ?`.

### Prompt brittleness — model học luôn cả khuôn câu hỏi

Data sinh máy móc từ **đúng một** template, 7.992.002 dòng không dòng nào lệch — nên model coi khuôn
là một phần của bài toán:

| prompt | model | đúng |
|---|---|---|
| `54 + 33 = ?` | **87** ✓ | 87 |
| `54+33=?` (dính liền) | 1318 ✗ | |
| `54+33 = ?` (chỉ toán tử dính) | 94 ✗ | |
| `54 + 33 =` (thiếu `?`) | 227 ✗ | |

Hai điều kiện đều **bắt buộc**: dấu cách quanh toán tử (`54+33` tokenize khác hẳn `54 ␣ + ␣ 33`), và
token `?` cuối — model dùng chính nó làm tín hiệu bắt đầu sinh đáp án. Khi test tay phải gõ đúng
`561 - -432 = ?`. `sow_math_eval.py` không dính lỗi này vì nó cắt prompt trực tiếp từ dòng jsonl nên
khuôn luôn chuẩn.

## Việc còn lại — bottleneck là data, không phải size

1. **Số ngắn** (73% ở 1 chữ số): oversample cặp 1–2 chữ số khi sinh data thay vì để tích Descartes
   quyết định tần suất.
2. **Extrapolation** (0%): `ADD_base_8M` chặn ở ±999 nên model không có cách nào biết số 4 chữ số.
   Muốn có thì phải sinh data trải nhiều độ dài chữ số.
3. **Prompt brittleness**: trộn nhiễu khuôn vào data (bỏ dấu cách, bỏ `?`, random case, chữ số
   fullwidth) — `ADD_en_base_1M-v2` của repo gốc (98,60% exact-match, đề chữ tiếng Anh) đã chứng minh
   hướng này hiệu quả. Hiện 100% dòng train dùng đúng một khuôn nên model sập ngay khi khuôn lệch.
4. Epoch 2 **không đáng làm**: loss đã phẳng từ step ~5k và điểm in-range 3 chữ số đã 100%.

## File trong folder

| File | |
|---|---|
| `sow_math_train.py` | trainer (kernel CUDA fp32 nhúng sẵn + on-disk `cuda/`) + planner ngân sách VRAM |
| `sow_math_train2.py` | **v2**: Adafactor (factored 2nd moment) + `grad_accum` + planner nhận bytes/param. Cùng model math với v1, nhưng ~8 B/param thay vì 16 ⇒ cùng 16 GB chạm **1,32B** (v1: 347M). Xem `EXPERIMENTS.md` E5–E7 |
| `EXPERIMENTS.md` | nhật ký đo/train: cấu hình, GPU, kt/s, VRAM, link Kaggle + wandb |
| `sow_math_data.py` | dataset: `gen` / `download` / `tokenize` / `verify` / `upload` lên HuggingFace |
| `sow_math_prepare.py` | jsonl → `.bin` uint16, streaming, shuffle theo offset (đường Python, `tokenize --python`) |
| `json2bin/` (gốc repo) | fork Rust của json2bin v0.3.0 (Apache-2.0) — tokenizer nhanh, có shuffle; xem README riêng |
| `sow_math_infer.py` | inference RNN-mode (không cần kernel), dense mặc định |
| `sow_math_chat.py` | REPL streaming |
| `sow_math_eval.py` | exact-match + tách in-range/extrapolation |
| `sow_math_quant.py`, `sow_math_packed_io.py` | kèm theo để `--bitnet` (thăm dò ternary hoá **sau** train) chạy được |
| `tokenizer/` | tokenizer TRIE + vocab 65536, vendored (không phụ thuộc repo ngoài) |
| `scripts/push_kernel.py` | rewrite CFG + push job lên Kaggle runner |
| `scripts/upload_data.py`, `scripts/kg.py` | upload dataset Kaggle / status / tải output (KGAT token) |
| `NOTICE` | attribution công thức lượng tử b1.58 (MIT) |

`--bitnet` **không phải** QAT: nó fake-quant backbone của một checkpoint dense lúc load, để đo xem
model dense chịu ternary hoá post-hoc tới đâu (đã đo: ternary 1.58-bit **không mất điểm nào** so với
fp32 trên task này — 118/118 in-range, 0/382 extrapolation — trong khi checkpoint nhỏ hơn 3,27×).

## HuggingFace

Dataset private: <https://huggingface.co/datasets/tritueviet/sow-math>

```bash
python3 sow_math_data.py upload --dry-run   # xem trước sẽ đẩy gì
python3 sow_math_data.py upload             # raw/ + data_pkg/ + eval_data/
```

Repo gồm `raw/ADD_base_8M.jsonl` (bản canonical, sha256 ở trên), `data_pkg/math_add8m.bin` (đầu vào
train thật), `data_pkg/math_add8m.meta.json` và `eval_data/`. Cần `HF_TOKEN` (hoặc `hf auth login`);
repo để **private**. Dataset cho Kaggle runner là `tritueviet/sow-math-add8m-data`, upload bằng
`scripts/upload_data.py`.
