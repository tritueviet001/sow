#!/bin/sh
# sow-math 2.2 parity gate: dump one micro-batch from the C++ engine, then replay it
# through 2.1's fp32-eager PyTorch model and diff loss / hidden / every grad norm.
#
#   sh tests/run_parity.sh [dump_dir]
#
# Env: SOW_REF (2.1 checkout, default ../2.1/sow-math) and SOW_TORCH_EXT (its cached
# torch_extensions dir, so the recurrence .so is a cache hit instead of a rebuild).
set -e
cd "$(dirname "$0")/.."
D=${1:-out_parity}
./build/sow_train dump=1 steps=1 accum=1 micro_bsz=1 out_dir="$D"
python3 tests/parity_py.py "$D" 12 768 65536 512 2048
