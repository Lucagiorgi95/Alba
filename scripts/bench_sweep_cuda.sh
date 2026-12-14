#!/usr/bin/env bash
# Training-throughput sweep on a Linux NVIDIA GPU (after scripts/setup_linux_cuda.sh), one JSON line per run:
#   bash scripts/bench_sweep_cuda.sh [out.jsonl]
# PyTorch vs flash-linear-attention GDN, with and without torch.compile and activation checkpointing.
# A failed run (out of memory, compile error) is recorded as {"failed": ...} with its last error line.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
OUT=${1:-bench_sweep.jsonl}
PEAK=${PEAK_TFLOPS:-165}          # RTX 4090 bf16 dense tensor TFLOP/s; set PEAK_TFLOPS for another GPU
: > "$OUT"
runs=(
  "--gdn-backend torch --seq 2048 --batch 8 --checkpointing"
  "--gdn-backend fla   --seq 2048 --batch 8 --checkpointing"
  "--gdn-backend fla   --seq 2048 --batch 8"
  "--gdn-backend fla   --seq 4096 --batch 4 --checkpointing"
  "--gdn-backend fla   --seq 4096 --batch 4"
  "--gdn-backend fla   --seq 4096 --batch 2"
  "--gdn-backend fla   --seq 2048 --batch 8 --checkpointing --compile"
  "--gdn-backend fla   --seq 4096 --batch 4 --checkpointing --compile"
)
for a in "${runs[@]}"; do
  log=$($PY scripts/bench_train.py $a --dtype bf16 --steps 4 --warmup 2 --peak-tflops "$PEAK" 2>&1)
  r=$(echo "$log" | grep '^{' | tail -1)
  if [ -n "$r" ]; then
    echo "$r" | tee -a "$OUT"
  else
    err=$(echo "$log" | grep -E 'Error|error' | tail -1 | tr '"' "'" | cut -c1-200)
    echo "{\"failed\": \"$a\", \"error\": \"$err\"}" | tee -a "$OUT"
  fi
done
