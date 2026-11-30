#!/bin/bash
# scai02 NVLink Job 2 (2x A100-80GB):
# Runs `looped_4l_width` (seed 43) + `looped_4l_ply` (seeds 42, 43) — ~12 to 15 hours total.
set -euo pipefail
cd "$(dirname "$0")/../.."

mkdir -p experiments/chess_tactics/results
export PYTHONUNBUFFERED=1

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NPROC=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)
else
  NPROC=$(nvidia-smi -L | wc -l | tr -d ' ')
fi

STEPS=${STEPS:-120000}

run_ddp() {
  local arch=$1
  local seed=$2
  local log="experiments/chess_tactics/results/chess_${arch}_seed${seed}.log"
  echo "=== [Job 2 | ${NPROC}x A100 NVLink] Starting ${arch} seed=${seed} (${STEPS} steps) ==="
  torchrun --nproc-per-node "${NPROC}" --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    experiments/chess_tactics/train_chess_tactics.py \
    --arch "${arch}" \
    --steps "${STEPS}" \
    --seed "${seed}" \
    --out_dir experiments/chess_tactics/results \
    2>&1 | tee "${log}"
}

run_ddp looped_4l_width 43
run_ddp looped_4l_ply 42
run_ddp looped_4l_ply 43

python experiments/chess_tactics/train_chess_tactics.py --summarize_dir experiments/chess_tactics/results \
  | tee experiments/chess_tactics/results/summary_final.log
