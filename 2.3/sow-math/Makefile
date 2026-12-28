# sow-math 2.2 — native C/C++/CUDA training engine
#
# SM env var picks the arch:  SM=75 (Kaggle T4)  |  SM=86 (RTX 3060, default)
# Build both with:            SM=75,86
SM ?= 86
NVCC   ?= nvcc
CUDADIR?= /usr/local/cuda
# PLAN §12.6 mục 4: `--ptxas-options=-v` in register/smem/spill của TỪNG kernel vào build log, và đó là
# cách duy nhất trả lời câu hỏi của §C1 ("bwd giữ 192+ register/thread => gần như chắc chắn spill")
# bằng số thay bằng suy đoán. PTXASV=0 tắt nó cho một build sạch log.
PTXASV ?= 1
PTXASFLAGS := $(if $(filter 0,$(PTXASV)),,-Xptxas -v)
BASEFLAGS := -O3 -std=c++17 -Xcompiler -Wall $(PTXASFLAGS) \
             -gencode arch=compute_$(SM),code=sm_$(SM)
# -lcuda (the driver library) is NOT needed and is NOT present on every image: Kaggle's CUDA 12.8
# box has libcuda.so.1 from the driver but no linker symlink, so `-lcuda` fails the link outright.
# The engine only ever calls the runtime API (cuda_runtime.h), so cublas + cudart is the truth.
LDLIBS := -lcublas -lcudart

SRC := src/core.cu src/wkv7.cu src/ops.cu src/model.cu src/adamw.cu src/muon.cu src/adafactor.cu src/ddp.cu src/data.cu src/vocab.cu
OBJ := $(SRC:.cu=.o)

HDR := src/core.h src/ops.h src/wkv7.h src/model.h src/adamw.h src/muon.h src/adafactor.h src/ddp.h src/data.h src/vocab.h

all: gradcheck train

# The link targets write into build/, which a fresh checkout does not have: order-only prereq, so
# `make` from a clean tree (Kaggle, CI) creates it and an up-to-date tree does not re-run mkdir.
build:
	@mkdir -p build

%.o: %.cu $(HDR)
	$(NVCC) $(BASEFLAGS) -Isrc -c $< -o $@

gradcheck: $(OBJ) tests/gradcheck.cu $(HDR) | build
	$(NVCC) $(BASEFLAGS) -Isrc $(OBJ) tests/gradcheck.cu -o build/gradcheck $(LDLIBS) -L$(CUDADIR)/lib64

train: $(OBJ) src/train.cu $(HDR) | build
	$(NVCC) $(BASEFLAGS) -Isrc $(OBJ) src/train.cu -o build/sow_train $(LDLIBS) -L$(CUDADIR)/lib64

# The .npz reader is a hand-written ZIP + DEFLATE + .npy stack, so the gate that judges it has to
# show the C++ what it decoded. Host-only: no cublas, no device code, links just the reader.
vocab_check: src/vocab.cu tests/vocab_check.cu src/vocab.h | build
	$(NVCC) $(BASEFLAGS) -Isrc src/vocab.cu tests/vocab_check.cu -o build/vocab_check -L$(CUDADIR)/lib64

test: gradcheck train vocab_check
	./build/gradcheck
	python3 tests/ckpt_equiv.py
	python3 tests/ckpt_peak.py
	python3 tests/ckpt_offload.py
	python3 tests/plan_peak.py
	python3 tests/muon_check.py
	python3 tests/muon_resume.py
	python3 tests/muon_dp.py
	python3 tests/int8_master.py
	python3 tests/adafactor.py
	python3 tests/phases.py
	python3 tests/lr_schedule.py
	python3 tests/dp_overlap.py
	python3 tests/dp_teardown.py
	python3 tests/vocab_map.py

clean:
	rm -f $(OBJ) build/*

.PHONY: all train test clean
