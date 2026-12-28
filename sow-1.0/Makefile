# sow-v1.1 — test targets.
#
#   make test    tải checkpoint mới nhất về data/checkpoints/ rồi chạy hội thoại
#                nhiều lượt qua nó (tests/chat_quality.py)
#   make smoke   test CI, không cần mạng cũng không cần checkpoint
#   make chat    mở terminal chat với đúng checkpoint đó (một prompt một hội thoại)
#   make chat-session  chat nhiều lượt, state hồi quy giữ xuyên các lượt
#
# Checkpoint nằm dưới data/ để đi chung đường với CKPT_DIR trong app/config.py, và cả
# thư mục đó đã bị .gitignore chặn sẵn.
#
# Repo relay được đẩy lại mỗi lần một session Kaggle chốt một checkpoint, nên `test` luôn
# hỏi Hub trước: nó so x-linked-etag (chính là sha256 của file) với cái đã lưu cạnh file,
# và chỉ tải khi hai giá trị lệch nhau. So theo dung lượng thôi thì không đủ — hai
# checkpoint cách nhau 200k step vẫn nặng giống hệt nhau vì shape không đổi.
SHELL    := /bin/bash
PY       := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

HF_REPO  := tritueviet/sow-ternary-mini-sft-relay
HF_FILE  := sow-ternary-final.pth
HF_URL   := https://huggingface.co/$(HF_REPO)/resolve/main/$(HF_FILE)
CKPT_DIR := data/checkpoints
CKPT     := $(CKPT_DIR)/$(HF_FILE)

# make test ARGS="--temperature 0.7 --max-tokens 400"
ARGS ?=

.PHONY: help test smoke model chat chat-session clean-model

help:
	@echo "make test         tải checkpoint mới nhất + chạy test hội thoại nhiều lượt"
	@echo "make smoke        test CI (không mạng, không checkpoint)"
	@echo "make model        chỉ tải/cập nhật checkpoint"
	@echo "make chat         chat tay với checkpoint đã tải (mỗi prompt một hội thoại)"
	@echo "make chat-session chat nhiều lượt, giữ state hồi quy giữa các lượt"
	@echo "make clean-model  xoá checkpoint đã tải"
	@echo
	@echo "thêm cờ:          make test ARGS=\"--temperature 0.7 --only suy\""

test: model
	@$(PY) tests/chat_quality.py --weights $(CKPT) $(ARGS)

smoke:
	@$(PY) tests/smoke.py

chat: model
	@$(PY) engines/sow_ternary/sow_ternary_chat.py --weights $(CKPT) $(ARGS)

chat-session: model
	@$(PY) engines/sow_ternary/sow_ternary_chat_session.py --weights $(CKPT) $(ARGS)

model:
	@mkdir -p $(CKPT_DIR)
	@hdr=$$(curl -sIL --max-time 30 "$(HF_URL)" | tr -d '\r'); \
	size=$$(printf '%s\n' "$$hdr" | awk 'tolower($$1)=="x-linked-size:"{print $$2}' | tail -1); \
	etag=$$(printf '%s\n' "$$hdr" | awk 'tolower($$1)=="x-linked-etag:"{gsub(/"/,"",$$2); print $$2}' | tail -1); \
	if [ -z "$$size" ]; then \
	  if [ -s "$(CKPT)" ]; then echo "[model] không hỏi được Hub — dùng bản sẵn có $(CKPT)"; exit 0; fi; \
	  echo "[model] không hỏi được Hub và máy chưa có checkpoint nào" >&2; exit 1; \
	fi; \
	if [ -f "$(CKPT)" ] && [ "$$(stat -c%s '$(CKPT)')" = "$$size" ] && \
	   [ "$$(cat '$(CKPT).sha256' 2>/dev/null)" = "$$etag" ]; then \
	  echo "[model] đã mới nhất — $${etag:0:12} ($$((size/1000000)) MB)"; exit 0; \
	fi; \
	echo "[model] tải $(HF_FILE) — $$((size/1000000)) MB, $${etag:0:12}"; \
	if [ "$$(cat '$(CKPT).part.sha256' 2>/dev/null)" != "$$etag" ]; then rm -f '$(CKPT).part'; fi; \
	printf '%s' "$$etag" > '$(CKPT).part.sha256'; \
	if [ "$$(stat -c%s '$(CKPT).part' 2>/dev/null || echo 0)" != "$$size" ]; then \
	  curl -fL --retry 3 --progress-bar -C - -o '$(CKPT).part' "$(HF_URL)"; \
	fi; \
	got=$$(stat -c%s '$(CKPT).part'); \
	if [ "$$got" != "$$size" ]; then echo "[model] tải hụt: $$got/$$size byte" >&2; exit 1; fi; \
	mv '$(CKPT).part' '$(CKPT)'; mv '$(CKPT).part.sha256' '$(CKPT).sha256'; \
	echo "[model] xong → $(CKPT)"

clean-model:
	rm -f '$(CKPT)' '$(CKPT).sha256' '$(CKPT).part' '$(CKPT).part.sha256'
