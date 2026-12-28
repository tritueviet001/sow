# sow-v1.1

Bảng điều khiển web để huấn luyện ba biến thể model **son-of-wall** (~191M tham số) trên GPU
Kaggle miễn phí, nối nhiều tài khoản lại thành một lượt train dài liên tục.

Một session Kaggle chỉ sống được vài giờ và mỗi tài khoản chỉ có 30 giờ GPU/tuần. Công cụ này
chia một lượt train dài thành từng session vừa cỡ, đẩy lần lượt sang tài khoản nào còn quota, và
chuyển checkpoint giữa các session qua một repo Hugging Face — nên lượt train tự chạy tiếp mà
không cần ai ngồi canh.

## Ba loại training

Lấy nguyên từ repo `son-of-wall`, mỗi loại là một file trainer chạy độc lập:

| Loại | Nguồn | Nội dung |
|---|---|---|
| `sow-match` | `sow-match/sow_match_train.py` | Dense fp32, backbone `nn.Linear`. Bản tham chiếu. |
| `sow-ternary` | `sow-ternary/sow_ternary_train.py` | BitNet b1.58 — trọng số ternary {−1,0,+1} + activation int8, QAT với straight-through estimator. |
| `sow-deepembed` | `sow-deep-embed-ternary/sow_deepembed_train.py` | `sow-ternary` + DeepEmbed: bảng tra per-token nhân vào hidden của ffn. |

Bản gốc của cả ba nằm trong `engines/` và ở chế độ chỉ đọc. Muốn sửa thì tạo một bản sao trong
UI — bản sao lưu trong SQLite và được kiểm tra cú pháp + khối `CFG` mỗi lần lưu.

## Chạy

```bash
pip install -r requirements.txt
./run.sh                      # mặc định 0.0.0.0:8080
PORT=9000 ./run.sh            # đổi cổng
SOW_POLL_INTERVAL=300 ./run.sh  # đổi chu kỳ theo dõi (giây, mặc định 600 = 10 phút)
```

Tài khoản đăng nhập đọc từ dòng `username:` / `password:` đầu tiên trong `server.md`. Các dòng
`account:` / `pass:` phía dưới là login SSH của máy chủ và **không** dùng để đăng nhập web.

`server.md` **không nằm trong git** — nó chứa cả mật khẩu web lẫn login root của hai máy chủ, mà
lịch sử git thì không xoá được và mỗi lần clone là một lần phát tán. Trên mỗi máy hãy chép
`server.md.example` thành `server.md` rồi điền giá trị thật:

```bash
cp server.md.example server.md && chmod 600 server.md && $EDITOR server.md
```

## Ba việc công cụ này làm

### 1. Quản lý tài khoản Kaggle

Thêm token `KGAT_*` cho từng tài khoản. Với mỗi tài khoản UI cho biết:

* **Giờ GPU còn lại** trong cửa sổ tuần hiện tại và ngày reset (`/api/v1/kernels/quota`)
* **Session đang chạy** — Kaggle không có endpoint liệt kê session, nên hệ thống thăm dò trạng
  thái của N notebook chạy gần nhất; notebook nào `queued`/`running` thì đang chiếm GPU
* **Notebook** và **dataset**, sắp mới nhất trước, lọc được private/public, xoá được từ UI

Vào tab là **mọi tài khoản mở sẵn** và panel session tự nạp, vì câu hỏi hay phải trả lời nhất ở
đây — *tài khoản nào đang chạy* — nằm trong panel chứ không nằm ngoài.

Câu trả lời đó **hiện ngay từ khung hình đầu**: session nào server tự phóng thì server đã ghi
trong SQLite rồi, `/api/running-sessions` đọc thẳng ra (không gọi Kaggle) nên panel vẽ được job,
step và loss trong vài chục milli-giây, kèm pill *đang chạy* ngay trên đầu thẻ tài khoản. Bản quét
Kaggle chạy sau và ghi đè lên — nó là bản chính xác hơn, vì thấy cả session không do server này
phóng.

Mỗi bản quét tốn một `kernels/list` cộng một `kernels/status` cho mỗi notebook. Các `status` chạy
song song trên `SOW_SESSION_SCAN_WORKERS` (mặc định 6) luồng với timeout
`SOW_SESSION_SCAN_TIMEOUT_S` (mặc định 20 giây) — làm tuần tự với timeout 120 giây thì một
notebook Kaggle không chịu trả lời là giữ cả panel hàng phút. UI vẫn nạp hai tài khoản một lượt:
sáu tài khoản mở cùng lúc là một cụm ~80 request và Kaggle trả 429. Notebook nào không đọc được
trạng thái thì panel nói rõ số lượng, và session server đang theo dõi mà bản quét không thấy vẫn
được liệt kê với ghi chú *Kaggle chưa xác nhận* — im lặng bỏ đi thì thành "không có gì chạy".

Token lưu mã hoá trong SQLite bằng khoá ở `data/secret.key` (mode 0600).

> Client Kaggle ở `app/kaggle_client.py` gọi REST trực tiếp vì CLI `kaggle` trên pip chỉ hỗ trợ
> basic-auth kiểu `kaggle.json` cũ, không dùng được token `KGAT_*`.

### 2. Huấn luyện nhiều session, nhiều tài khoản

Một **job** gồm: một script, một dataset `.bin` (kèm `.idx` nếu có) trên Hugging Face, một HF
token, một repo relay checkpoint, và danh sách tài khoản Kaggle theo thứ tự muốn dùng.

Mỗi chu kỳ (mặc định 10 phút) bộ điều phối:

1. Thăm dò session đang bay: trạng thái từ Kaggle, còn tiến độ (step/loss/phase) từ
   `progress.json` và `session_tail.log` mà kernel tự đẩy lên repo relay
2. Khi session kết thúc, tải checkpoint mới nhất về server (chỉ giữ **một** bản cho mỗi job,
   bản cũ bị ghi đè)
3. Chọn tài khoản kế tiếp còn quota rồi push session sau, **với thời lượng vừa đúng số
   quota account đó còn**

Điểm 3 không phải "cứ đẩy 500 phút": một session 500 phút đẩy vào account chỉ còn 4 giờ sẽ bị
Kaggle cắt giữa bước, epilogue không chạy, và mất trắng phần train kể từ lần mirror gần nhất
— trong khi 4 giờ quota đó cũng tiêu luôn. Nên `time_budget_min` của session được cắt xuống
bằng quota còn lại trừ 20 phút setup (pip, tải 4 GB data, cài lại torch, compile CUDA đều
tính vào giờ GPU), để **trainer** là thứ kết thúc session chứ không phải Kaggle. Account nào
đủ cho cả session được ưu tiên; không ai đủ thì account nhiều quota nhất chạy một session
ngắn. Sàn là 30 phút quota (`SOW_MIN_GPU_HOURS`) — dưới mức đó session không qua nổi prelude.

Kernel sinh ra gồm ba phần (`app/kernel_builder.py`):

* **prelude** — bắt `stdout`/`stderr` của chính nó vào một file, cài `huggingface_hub`, tải
  `.bin`/`.idx` và checkpoint resume từ Hugging Face, rồi bật một luồng watchdog
* **trainer** — script của bạn, chỉ khác ở khối `CFG` đã được ghi đè
* **epilogue** — đẩy nốt checkpoint cuối, xoá `ckpt_prev.pt` và squash lịch sử repo để chỉ còn
  đúng bản mới nhất

Watchdog quan trọng hơn vẻ ngoài của nó: Kaggle giết session lúc hết giờ mà không báo trước và
epilogue sẽ không bao giờ chạy. Không có bản mirror giữa chừng thì mất trắng cả session; có nó
thì session chết vẫn resume được từ chỗ đã mirror. Nó chạy hai nhịp khác nhau:

| Nhịp | Mặc định | Nội dung |
|---|---|---|
| **heartbeat** | 5 phút (`SOW_HEARTBEAT_MIN`) | `progress.json` + `session_tail.log` + `train_log.csv` — vài chục KB, một commit |
| **mirror checkpoint** | 30 phút (`SOW_MIRROR_EVERY_MIN`) | `ckpt_latest.pt` 2,3 GB, chỉ khi trainer đã ghi bản mới, xong thì squash lịch sử luôn |

Squash ngay sau mỗi lần mirror chứ không chờ epilogue: 16 revision × 2,3 GB trong một session
là 37 GB storage cho đúng một file hữu ích, mà session có thể chết trước khi tới epilogue.

**Repo relay tạo ở chế độ public**, và đó là quyết định về dung lượng chứ không phải về chia sẻ.
Squash đưa lịch sử về một commit nhưng Hugging Face không thu hồi LFS object ngay, nên số đo
thật vẫn leo: relay của run SFT lên 20,6 GB sau 8 lần push, relay của run pretrain kết thúc ở
59,6 GB cho đúng một file 2,29 GB. Để private thì con số đó tính vào hạn mức storage riêng của
tài khoản và run chết khi hết hạn mức; public thì không. Trong repo không có gì phải giấu:
checkpoint, `progress.json`, `train_log.csv` và phần cuối stdout của kernel. Token nằm trong
notebook, và notebook vẫn private.

Tên tài khoản Kaggle đang chạy thì **không** được đẩy lên đây: `progress.json` không còn field
`account`/`kernel`, và prelude in slug của kernel chứ không in phần owner (owner chính là
username Kaggle). Server không mất gì vì đã có sẵn — `job_log` ghi `session N pushed to
owner/slug on label`, và `job_sessions.kernel_ref` là thứ UI dùng để link tới notebook.

Tab **Dữ liệu & Script** liệt kê mọi repo HF của cài đặt này thành link mở được: chiều **vào** là
dataset trainer đọc, chiều **ra** là repo relay của từng job, kèm link tới `ckpt_latest.pt`,
`progress.json`, `session_tail.log`, `train_log.csv`. Trước đó những id này chỉ nằm trong form
lúc tạo job, nên muốn biết một run đang đọc/ghi ở đâu là phải đi tìm.

**Vì sao relay qua Hugging Face chứ không qua Kaggle Dataset:** token của tài khoản A không thêm
được dataset vào tài khoản B, nên chuyển checkpoint bằng Dataset sẽ phải đi vòng qua server —
tốn băng thông và đĩa của server cho mỗi lần đổi tài khoản. Đi qua HF thì cả hai đầu đều là tốc
độ datacenter, server chỉ tải về khi cần chạy inference.

### 3. Log: xem được session đang chạy tới đâu, hỏng ở đâu

**Kaggle không cho đọc log của kernel đang chạy** (403 `kernels.get`). Trong 8 tiếng, một
session là hộp đen: crash, đang cài torch, hay đang train ngon — nhìn từ ngoài giống nhau hết.
Nên kernel tự giữ một bản `stdout` của mình rồi đẩy phần cuối lên repo relay
(`session_tail.log`), kèm `progress.json` có cả **phase**:

```
prelude → fetching data → fetching checkpoint → trainer → epilogue → complete
                                                        ↘ crashed / exited / failed
```

Ba nơi ghi log, mỗi nơi trả lời một câu hỏi khác nhau:

| Nơi | Xem bằng | Trả lời |
|---|---|---|
| `job_log` (SQLite) | thẻ job trong UI, `/api/jobs/{id}/log?level=error` | chuyện của một job: push session nào, chọn account nào, quota bao nhiêu, tải checkpoint mấy MB/s |
| `data/logs/sow.log` | tab **Log hệ thống**, `/api/logs?level=WARNING&q=…` | chuyện của server: mỗi tick, mỗi lỗi HTTP kèm status + body, traceback đầy đủ |
| `session_tail.log` trên repo relay | nút **Log trực tiếp** trên thẻ job | chuyện bên trong kernel đang chạy: `[data]`, `[resume]`, `step … loss …`, traceback |

File log nằm trong `SOW_DATA_DIR` (ngoài checkout) nên deploy không xoá được — log của lần
trước deploy chính là thứ cần đọc khi bản mới có vấn đề. Rotate 8 MB × 5 file.

Những thứ được phát hiện và báo tự động:

* **Session treo** — Kaggle báo `running` nhưng không có heartbeat quá `SOW_STALL_AFTER_MIN`
  (25 phút) ⇒ ghi `STALLED?` kèm link kernel. Đây là dạng lỗi trước đây không nhìn thấy được.
* **Traceback / FATAL / OOM** trong log kernel ⇒ trích đúng vài dòng đó vào `job_log` mức
  `error`, thay vì để nằm trong 5 MB log không ai mở.
* **Vòng lặp nền chết hoặc kẹt** — `/api/orchestrator` báo `healthy: false` khi một tick không
  xong sau 3 chu kỳ; `/api/health` cũng trả `seconds_since_last_tick`.
* **`invalidDatasetSources`** trong phản hồi push (Kaggle báo attach thất bại bằng body chứ
  không phải lỗi).

### 4. Inference và đo token/giây

Nạp checkpoint mới nhất của một job và chạy trên CPU của chính máy chủ. Kết quả kèm tốc độ
**prefill** và **decode** tách riêng — hai chi phí khác nhau, gộp lại thành một số sẽ giấu mất
cái nào đang chậm. Có sẵn danh sách prompt mẫu và một nút benchmark chạy nhiều prompt rồi lấy
trung bình.

Đọc được cả checkpoint thường lẫn định dạng packed 2-bit của `sow_*_packed_io.py`.

## Tiếp quản một run đang chạy tay

Run `sow-ternary` trong repo `son-of-wall` được đẩy tay từng phiên và chuyển checkpoint qua
**Kaggle Dataset**; công cụ này resume từ `ckpt_latest.pt` trong **repo relay Hugging Face**.
`deploy/takeover_from_kaggle.py` chuyển một run như thế sang đây:

```bash
# chạy trên máy chủ, dùng venv của app (cần torch để verify)
/opt/sow-v1.1/.venv/bin/pip install 'huggingface_hub>=0.24' hf_transfer   # một lần
/opt/sow-v1.1/.venv/bin/python /opt/sow-v1.1/deploy/takeover_from_kaggle.py \
    --kernel tritueviet/sow-ternary-mini-pretrain --account tritueviet \
    --relay tritueviet/sow-ternary-mini-pretrain-relay \
    --hf-token-file /root/.sow-hf-token --work /var/lib/sow/takeover \
    --expect-size 2293105351 --expect-step 101018
```

Nó lấy token Kaggle **từ database của app** (đã mã hoá ở đó, không cần truyền qua dòng lệnh),
tải output kernel về, `torch.load` để đọc `step`/`tokens_seen` và đếm tensor non-finite, rồi
upload lên repo relay kèm `progress.json`. Hai mốc `--expect-size` / `--expect-step` là bắt
buộc trên thực tế: `kernels/output` **không** trả size file nào, và mọi checkpoint của run này
đều **cùng đúng một size** (shape không đổi), nên chỉ `step` bên trong mới phân biệt được phiên.

Chạy trên máy chủ chứ không trên laptop vì cả hai chặng đều là datacenter: đo được 9,7 MB/s
xuống từ Kaggle và 26,8 MB/s lên Hugging Face, tổng ~6 phút cho 2,29 GB.

Sau đó tạo job như thường, và truyền thêm `last_step` / `last_tokens` để phần trăm tiến độ và
ngân sách token đúng ngay từ tick đầu (kernel resume từ relay bất kể có hai số này hay không —
chúng chỉ là sổ sách).

## Triển khai

Bản chạy thật: **https://sow.uptool.io.vn** (47.236.100.116)

| | |
|---|---|
| Mã nguồn | `/opt/sow-v1.1` — working tree thuần, deploy được phép ghi đè |
| Trạng thái | `/var/lib/sow/data` — SQLite, `secret.key`, checkpoint, `logs/sow.log`. **Nằm ngoài checkout**, deploy không chạm tới |
| Đăng nhập | `/var/lib/sow/server.md` (mode 600), symlink vào checkout |
| Service | `sow.service`, chạy dưới user `sow`, nghe `127.0.0.1:8080` |
| Reverse proxy | nginx vhost `sow.uptool.io.vn`, HTTPS Let's Encrypt, HTTP tự chuyển sang HTTPS |
| Gia hạn chứng chỉ | `certbot.timer` của hệ thống, chạy 2 lần/ngày, gia hạn trước hạn 30 ngày |

```bash
systemctl status sow          # trạng thái
journalctl -u sow -f          # log trực tiếp
tail -f /var/lib/sow/data/logs/sow.log   # log của app, sống qua cả deploy
systemctl restart sow         # khởi động lại
curl https://sow.uptool.io.vn/api/health
```

**Deploy không được làm mất dữ liệu.** Ba thứ giữ điều đó đúng: state nằm ngoài checkout
(`SOW_DATA_DIR=/var/lib/sow/data`); schema chỉ **thêm** cột qua `db.MIGRATIONS` chứ không bao giờ
drop/recreate (mất bảng `kaggle_accounts` là mất hết token đã nhập); và bản gốc trainer trong
`engines/` được đồng bộ lại vào script seed mỗi lần khởi động, còn bản sao do người dùng tạo thì
không bị chạm tới. Migration chạy hai lần liên tiếp phải là no-op — CI kiểm đúng điều đó.

Máy chủ chỉ có 1,6 GB RAM và đang chạy sẵn hai site khác, nên có thêm **4 GB swap** — nạp một
checkpoint fp32 191M tham số vượt xa RAM vật lý và sẽ OOM cả máy nếu không có. `MemoryMax=3G`
trong unit file chặn không cho service kéo sập các site còn lại. Torch cài từ index CPU
(`--index-url .../whl/cpu`); index mặc định kéo về ~2,5 GB thư viện CUDA vô dụng ở đây.

## CI/CD

`.github/workflows/ci.yml` chạy trên mỗi push và pull request:

**check** — cài dependency, đối chiếu md5 của `sow_vocab.txt` (git từng làm hỏng file này một lần,
xem `.gitattributes`), compile toàn bộ module, rồi chạy `tests/smoke.py`: 26 kiểm tra gồm cổng đăng
nhập, endpoint không cho gọi khi chưa đăng nhập, ba trainer seed đủ, cả ba sinh ra kernel hợp lệ,
kernel có đủ phần tự đẩy log về (tee stdout, heartbeat, excepthook, fail-fast), migration chạy hai
lần vẫn không đổi dữ liệu, seed script đi theo `engines/`, số học quota một session, tokenizer
round-trip. Không đụng tới Kaggle hay Hugging Face — CI không có credential và không cần.

**deploy** — chỉ chạy khi check xanh và commit nằm trên `main`. SSH bằng user `sow` (không phải
root; user này chỉ có quyền sudo đúng ba lệnh `systemctl` cho service `sow`) rồi chạy
`deploy/remote-deploy.sh`. Script đó fetch, checkout, compile thử **trước khi** restart, rồi thăm dò
`/api/health` cho tới khi thấy đúng commit sha vừa đẩy. Nếu không thấy trong 60 giây thì tự
checkout lại commit cũ, restart, và in log ra — nên một commit hỏng không để lại site chết.

Secret cần có trên repo: `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY`, `DEPLOY_KNOWN_HOSTS`.
Khoá SSH server dùng để pull là deploy key **read-only** của chính repo này.

Deploy tay khi cần:

```bash
gh workflow run ci.yml --repo tritueviet/sow-v1.1
# hoặc, ngay trên máy chủ:
sudo -u sow bash /opt/sow-v1.1/deploy/remote-deploy.sh origin/main
```

## Cấu trúc

```
.github/workflows/   CI: kiểm tra rồi deploy lên sow.uptool.io.vn
deploy/
  remote-deploy.sh   script chạy trên máy chủ, có rollback
  takeover_from_kaggle.py  đưa một run đẩy tay vào repo relay của app
tests/smoke.py       26 kiểm tra CI chạy trước khi cho deploy
app/
  config.py          đường dẫn, hằng số, đọc credential từ server.md
  logging_setup.py   file log rotate + lọc access log ồn + đọc tail cho UI
  db.py              schema SQLite + migration thêm cột (không drop) + helper
  security.py        session đăng nhập, mã hoá token khi lưu
  kaggle_client.py   REST client cho token KGAT
  hf_client.py       HF Hub: whoami, liệt kê file, tạo repo
  kernel_builder.py  ghép prelude + trainer + epilogue thành kernel
  orchestrator.py    vòng lặp nền: thăm dò, xoay tài khoản, vòng đời checkpoint
  inference.py       inference CPU + đo tok/s
  main.py            FastAPI
engines/             bản gốc ba trainer + tokenizer, chỉ đọc
static/              UI một trang, không cần build
data/                SQLite, secret.key, checkpoint, logs/sow.log (không commit)
```

## Lưu ý khi vận hành

* **Cookie bật cờ `secure` khi có `SOW_SECURE_COOKIE=1`** — đã bật trên máy chủ vì có TLS. Chạy
  local trên `http://127.0.0.1` thì để tắt, nếu không trình duyệt sẽ vứt cookie ngay khi nhận.
* **`data/secret.key` là thứ giải mã được mọi token đã lưu.** Mất khoá thì phải nhập lại token;
  lộ khoá cùng với `data/sow.db` thì lộ token.
* **Kaggle tự đặt slug cho kernel theo tiêu đề**, không theo trường `slug` gửi lên. Hệ thống lấy
  `ref` trong phản hồi push làm chuẩn — sửa chỗ này thì đừng bỏ hành vi đó, nếu không mọi lệnh
  status/log về sau đều 403.
* **Log của kernel đang chạy bị Kaggle chặn** (403 `kernels.get`). Tiến độ chỉ đọc được sau khi
  session kết thúc, hoặc qua `progress.json` mà watchdog đẩy lên repo relay.
* **`time_budget_min` bị kẹp** xuống `config.KAGGLE_SESSION_MAX_MIN`, vì trainer phải tự thoát
  trước khi Kaggle giết session, nếu không epilogue không chạy.
* Một job đang `running` mà bấm **Tạm dừng** thì không push session mới nữa, nhưng session đang
  bay vẫn được theo dõi đến khi xong.
* **`exit_tokens` là tổng tích luỹ, không phải per-session.** `lr_at()` tính cosine theo
  `tokens_seen` cộng dồn qua các phiên resume, nên phải đặt tổng ngân sách ngay từ phiên đầu; đặt
  theo một phiên thì cosine đóng chu kỳ sớm và các phiên sau chạy ở `lr_final`.
* **API tree của Hugging Face phân trang 50 entry.** `list_repo_files` phải đi theo header `Link`
  — repo `sow-mini-data-v1` có 221 file, đọc một trang thì `.bin` không hiện trong picker và repo
  trông như không chứa file đó.

## Giấy phép

Ba trainer trong `engines/` lấy từ `son-of-wall`; xem `NOTICE`.
