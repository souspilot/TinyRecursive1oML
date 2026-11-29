#!/bin/bash
# Zero-Confounder Non-Toy Experiment: Liar's Dice (1d6, 24,576 infosets, 80/20 holdout)
# Runs 5 matched-parameter methods x 3 seeds = 15 runs across 2x A100-80GB in parallel
# (no NCCL/NVLink required — works identically on scai01, scai02, and scai03!).
#
# Estimated total wall-clock on 2x A100-80GB: ~1.2 - 1.8 hours (request 3h SLURM limit).
# Override defaults if desired: STEPS=8000 SEEDS="42 43 44" bash experiments/liars_dice/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

mkdir -p experiments/liars_dice/results
export PYTHONUNBUFFERED=1

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPUS=()
  while IFS= read -r line; do
    [ -n "${line}" ] && GPUS+=("${line}")
  done < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
fi

GPU0=${GPUS[0]:-0}
GPU1=${GPUS[1]:-${GPU0}}
STEPS=${STEPS:-12000}
SEEDS=${SEEDS:-"42 43 44"}

echo "Running Liar's Dice (1d6) 5-arm experiment across GPU0=${GPU0} and GPU1=${GPU1} (steps=${STEPS}, seeds=${SEEDS})"

# Balance workloads across both GPUs:
#   GPU 0: feedforward + trm_looped + coupled_gda
#   GPU 1: ebr_descent + coupled_eg  (EBR has 2nd-order autograd, EG has 2x saddle steps)
run_queue() {
  local gpu=$1
  shift
  for method in "$@"; do
    for seed in ${SEEDS}; do
      echo "[GPU ${gpu}] Starting ${method} seed=${seed}..."
      CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH=experiments/liars_dice \
        python experiments/liars_dice/train_liars_dice.py \
        --method "${method}" \
        --steps "${STEPS}" \
        --seed "${seed}" \
        --out_dir experiments/liars_dice/results \
        > "experiments/liars_dice/results/${method}_seed${seed}.log" 2>&1
      echo "[GPU ${gpu}] Finished ${method} seed=${seed}."
    done
  done
}

if [ "${GPU0}" != "${GPU1}" ]; then
  run_queue "${GPU0}" feedforward trm_looped coupled_gda &
  PID0=$!
  run_queue "${GPU1}" ebr_descent coupled_eg &
  PID1=$!
  wait "${PID0}"
  wait "${PID1}"
else
  run_queue "${GPU0}" feedforward trm_looped ebr_descent coupled_gda coupled_eg
fi

PYTHONPATH=experiments/liars_dice python experiments/liars_dice/train_liars_dice.py \
  --summarize_dir experiments/liars_dice/results | tee experiments/liars_dice/results/summary.log
