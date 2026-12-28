# sow-math-c — a PyTorch-free trainer for the sow-math RWKV-7 arithmetic model.
#
#   make            build build/sow_math_c (host TUs with gcc, device TUs with nvcc)
#   make plan       build + print the VRAM/shape budget (no GPU needed at runtime)
#   make init       build + init weights, print the ternary code distribution
#   make smoke      build + a short real run on the local GPU
#   make clean
#
# ARCH defaults to `native` so a local RTX 3060 and a Kaggle T4 both compile for
# themselves. The 13B target is sm_75 (T4); override with ARCH=sm_75.

ARCH      ?= native
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CC        ?= gcc

BUILD   := build
BIN     := $(BUILD)/sow_math_c

CFLAGS  := -O2 -std=c11 -Iinclude -Wall -Wextra -Wno-unused-parameter -fopenmp
NVFLAGS := -O3 -std=c++17 -Iinclude -arch=$(ARCH) --use_fast_math \
           -Xptxas -O3 --extra-device-vectorization -lineinfo
LDFLAGS := -L$(CUDA_HOME)/lib64 -lcublas -lcudart -lm -Xcompiler -fopenmp

C_SRC   := $(wildcard src/*.c)
CU_SRC  := $(wildcard src/cuda/*.cu)
OBJ     := $(patsubst %.c,$(BUILD)/%.o,$(C_SRC)) $(patsubst %.cu,$(BUILD)/%.o,$(CU_SRC))
DEPS    := $(wildcard include/*.h)

.PHONY: all plan init smoke clean check

all: $(BIN)

$(BIN): $(OBJ)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD)/%.o: %.c $(DEPS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.cu $(DEPS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c $< -o $@

# --mode plan touches no CUDA call, so it runs on a machine with no GPU.
plan: $(BIN)
	./$(BIN) --mode plan --n_layer 38 --n_embd 5120 --vocab_size 65536

init: $(BIN)
	./$(BIN) --mode init --n_layer 4 --n_embd 512 --ctx_len 512

smoke: $(BIN)
	./$(BIN) --mode smoke --smoke_steps 40 --n_layer 4 --n_embd 512 --ctx_len 512 \
	    --micro_bsz 2 --data_file ../sow-math/data_pkg/math_add8m.bin

clean:
	rm -rf $(BUILD)
