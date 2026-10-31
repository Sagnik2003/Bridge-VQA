#!/bin/bash
# Full benchmark queue, pinned to GPU 0 (shared machine: GPU 1 belongs to other users).
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
model=$1; shift
for ds in "$@"; do
  .venv/bin/python -m bench.run --model "$model" --dataset "$ds" --bs ${BS:-512} 2>&1 | grep -v -i warn
done
