#!/bin/bash
# Job 1 (2x A100-80GB): Path 1 Recurrent-Depth LLM Latent-Branching Kill Test
# Expected total wall-clock on 2x A100-80GB: ~1.5 - 2.2 hours (request 3.5h - 4h SLURM limit).
#
# Runs:
#   Step 1A (~15-20 min): Zero-shot `huginn-0125` (3.5B) path-independence contraction & generation probe
#   Step 1B (~75-105 min): ~85M Huginn-style Causal Recurrent-Depth Transformer across 3 methods
#     (`ce_standard`, `latent_bestofk`, `latent_repulsive_bok`) + automatic GO/KILL summary table
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NPROC=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)
else
  NPROC=$(nvidia-smi -L | wc -l | tr -d ' ')
fi

STEPS=${STEPS:-10000}
SEED=${SEED:-42}

mkdir -p kill_tests/results
export PYTHONUNBUFFERED=1

echo "================================================================"
echo "[Path 1A] Running Huginn-0125 (3.5B) zero-shot contraction probe on ${NPROC} GPU(s)..."
echo "================================================================"
if [ -d "kill_tests/assets/huginn-0125" ]; then
  PYTHONPATH=kill_tests/path1_llm torchrun --nproc-per-node "${NPROC}" --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    kill_tests/path1_llm/huginn_probe.py \
    --model_path kill_tests/assets/huginn-0125 \
    --out_json kill_tests/results/path1_huginn_probe.json \
    2>&1 | tee kill_tests/results/path1a.log || echo "WARNING: Path 1A failed (see kill_tests/results/path1a.log); continuing to Path 1B..."
else
  echo "WARNING: kill_tests/assets/huginn-0125 not found (run bash kill_tests/download_assets.sh first). Skipping 1A."
fi

for METHOD in ce_standard latent_bestofk latent_repulsive_bok; do
  echo "================================================================"
  echo "[Path 1B] Training Causal Recurrent-Depth LM: ${METHOD} (${STEPS} steps on ${NPROC} GPU(s))"
  echo "================================================================"
  PYTHONPATH=kill_tests/path1_llm torchrun --nproc-per-node "${NPROC}" --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    kill_tests/path1_llm/train_causal_looped.py \
    --method "${METHOD}" \
    --steps "${STEPS}" \
    --seed "${SEED}" \
    --out_dir kill_tests/results \
    2>&1 | tee "kill_tests/results/path1b_${METHOD}.log"
done

PYTHONPATH=kill_tests/path1_llm python kill_tests/path1_llm/train_causal_looped.py --summarize_dir kill_tests/results | tee kill_tests/results/path1b_summary.log
