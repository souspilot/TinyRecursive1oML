#!/bin/bash
# Job 1 (2x A100-80GB): Path 1 Recurrent-Depth LLM Latent-Branching Kill Test
# Runs single-GPU processes in parallel across GPU0 and GPU1 (no NCCL/torchrun needed, avoiding
# shared-node P2P/NCCL hangs while keeping both 80GB GPUs 100% utilized!).
#
# Expected total wall-clock on 2x A100-80GB: ~1.2 - 1.5 hours.
#   GPU 0: Step 1A (`huginn_probe.py`, ~20m) -> Step 1B (`ce_standard`, ~35m)
#   GPU 1: Step 1B (`latent_bestofk`, ~40m)  -> Step 1B (`latent_repulsive_bok`, ~45m)
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p kill_tests/results
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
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
STEPS=${STEPS:-10000}
SEED=${SEED:-42}

echo "Launching Path 1A + 1B(ce_standard)                  on GPU ${GPU0}"
echo "Launching Path 1B(latent_bestofk + repulsive_bok)    on GPU ${GPU1}"

run_gpu0() {
  if [ -d "kill_tests/assets/huginn-0125" ]; then
    CUDA_VISIBLE_DEVICES="${GPU0}" PYTHONPATH=kill_tests/path1_llm \
      python kill_tests/path1_llm/huginn_probe.py \
      --model_path kill_tests/assets/huginn-0125 \
      --out_json kill_tests/results/path1_huginn_probe.json \
      > kill_tests/results/path1a.log 2>&1 || echo "WARNING: Path 1A failed (see kill_tests/results/path1a.log)"
  fi
  CUDA_VISIBLE_DEVICES="${GPU0}" PYTHONPATH=kill_tests/path1_llm \
    python kill_tests/path1_llm/train_causal_looped.py \
    --method ce_standard \
    --steps "${STEPS}" \
    --seed "${SEED}" \
    --out_dir kill_tests/results \
    > kill_tests/results/path1b_ce_standard.log 2>&1
}

run_gpu1() {
  CUDA_VISIBLE_DEVICES="${GPU1}" PYTHONPATH=kill_tests/path1_llm \
    python kill_tests/path1_llm/train_causal_looped.py \
    --method latent_bestofk \
    --steps "${STEPS}" \
    --seed "${SEED}" \
    --out_dir kill_tests/results \
    > kill_tests/results/path1b_latent_bestofk.log 2>&1

  CUDA_VISIBLE_DEVICES="${GPU1}" PYTHONPATH=kill_tests/path1_llm \
    python kill_tests/path1_llm/train_causal_looped.py \
    --method latent_repulsive_bok \
    --steps "${STEPS}" \
    --seed "${SEED}" \
    --out_dir kill_tests/results \
    > kill_tests/results/path1b_latent_repulsive_bok.log 2>&1
}

if [ "${GPU0}" != "${GPU1}" ]; then
  run_gpu0 &
  PID0=$!
  run_gpu1 &
  PID1=$!
  wait "${PID0}"
  wait "${PID1}"
else
  run_gpu0
  run_gpu1
fi

PYTHONPATH=kill_tests/path1_llm python kill_tests/path1_llm/train_causal_looped.py \
  --summarize_dir kill_tests/results | tee kill_tests/results/path1b_summary.log
