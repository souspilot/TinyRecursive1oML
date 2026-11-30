#!/bin/bash
# Follow-up Controls & 2x2 Factorial Ablation (2x A100-80GB NVLink, ~6-7 hours):
#   1. `unlooped_12l_pv`      (seeds 42, 43) — Must-have control: unlooped 12L with EXACT same PV ply supervision
#   2. `looped_4l_turn_only`  (seed 42)      — Ablation: alternating MAX/MIN turn_emb WITHOUT PV ply loss
#   3. `looped_4l_pv_noturn`  (seed 42)      — Ablation: PV ply loss WITHOUT alternating MAX/MIN turn_emb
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
  echo "=== [Controls | ${NPROC}x A100 NVLink] Starting ${arch} seed=${seed} (${STEPS} steps) ==="
  torchrun --nproc-per-node "${NPROC}" --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    experiments/chess_tactics/train_chess_tactics.py \
    --arch "${arch}" \
    --steps "${STEPS}" \
    --seed "${seed}" \
    --out_dir experiments/chess_tactics/results \
    2>&1 | tee "${log}"
}

run_ddp unlooped_12l_pv 42
run_ddp unlooped_12l_pv 43
run_ddp looped_4l_turn_only 42
run_ddp looped_4l_pv_noturn 42

python experiments/chess_tactics/train_chess_tactics.py --summarize_dir experiments/chess_tactics/results \
  | tee experiments/chess_tactics/results/summary_with_controls.log
