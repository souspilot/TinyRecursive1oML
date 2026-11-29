#!/bin/bash
# Overnight Zero-Babysitting Pilot (2x A100-80GB):
# Faithful Unlooped 6L Transformer vs. Faithful 2L Looped Transformer (Matched Width AND Matched Params)
# across BOTH 80/20 Holdout (`holdout_frac=0.20`) AND Full-Game (`holdout_frac=0.00`), 5 seeds x 20k steps.
#
# Total runs: 3 archs x 2 regimes x 5 seeds = 30 runs (15 per GPU in parallel, zero NCCL/NVLink needed).
# Expected wall-clock on 2x A100-80GB: ~2.0 - 3.0 hours (comfortably inside a 20h overnight job).
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT_DIR="experiments/liars_dice/pilot_results"
mkdir -p "${OUT_DIR}"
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
STEPS=${STEPS:-20000}
SEEDS=${SEEDS:-"42 43 44 45 46"}

echo "Starting Faithful Overnight Pilot on GPU0=${GPU0}, GPU1=${GPU1} (steps=${STEPS}, seeds=${SEEDS})"

run_one() {
  local gpu=$1
  local arch=$2
  local ho=$3
  local seed=$4
  local tag="ho$(printf '%.0f' "$(echo "${ho} * 100" | bc -l 2>/dev/null || python -c "print(int(round(${ho}*100)))")")"
  local log="${OUT_DIR}/pilot_${arch}_${tag}_seed${seed}.log"
  echo "[GPU ${gpu}] ${arch} holdout=${ho} seed=${seed} ..."
  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH=experiments/liars_dice \
    python experiments/liars_dice/faithful_looped_pilot.py \
    --arch "${arch}" \
    --holdout_frac "${ho}" \
    --steps "${STEPS}" \
    --seed "${seed}" \
    --out_dir "${OUT_DIR}" \
    > "${log}" 2>&1 || echo "WARNING: ${arch} ${tag} seed=${seed} failed (see ${log})"
}

# GPU 0 runs holdout=0.20 (all 3 archs x 5 seeds = 15 runs)
# GPU 1 runs holdout=0.00 (all 3 archs x 5 seeds = 15 runs)
run_regime() {
  local gpu=$1
  local ho=$2
  for arch in unlooped_6l looped_2l_width looped_2l_params; do
    for seed in ${SEEDS}; do
      run_one "${gpu}" "${arch}" "${ho}" "${seed}"
    done
  done
}

if [ "${GPU0}" != "${GPU1}" ]; then
  run_regime "${GPU0}" 0.20 &
  PID0=$!
  run_regime "${GPU1}" 0.00 &
  PID1=$!
  wait "${PID0}"
  wait "${PID1}"
else
  run_regime "${GPU0}" 0.20
  run_regime "${GPU0}" 0.00
fi

PYTHONPATH=experiments/liars_dice python experiments/liars_dice/faithful_looped_pilot.py \
  --summarize_dir "${OUT_DIR}" | tee "${OUT_DIR}/summary.log"
