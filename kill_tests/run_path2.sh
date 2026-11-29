#!/bin/bash
# Job 2 (2x A100-80GB): Path 2 Saddle-Point / Minimax Game Reasoners Kill Test
# Expected total wall-clock on 2x A100-80GB: ~35 - 55 minutes (request 2h SLURM limit).
#
# Runs BOTH sub-experiments IN PARALLEL (1 A100 per sub-experiment):
#   GPU 0: Kill Test 2A — Imperfect-Information Extensive-Form Games (`kuhn_poker`, `leduc_poker`,
#          `imp_goofspiel_4`) comparing TRM, EBR, GRAM, Naive GDA, and Extragradient Saddle (`saddle_eg`)
#          on Support Validity and Exact Nash Exploitability (3 seeds each, both Imitation & Self-Play).
#   GPU 1: Kill Test 2B — Perfect-Information Tactical Hex (`4x4` + OOD `7..8`-ply depth scaling +
#          Unique-Refutation Trap Avoidance) comparing FeedForward, TRM, EBR, and Coupled Minimax.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p kill_tests/results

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

echo "Launching Path 2A (Imperfect-Info Nash Exploitability) on GPU ${GPU0}"
echo "Launching Path 2B (Tactical Hex Minimax & Traps)      on GPU ${GPU1}"

if [ "${GPU0}" != "${GPU1}" ]; then
  CUDA_VISIBLE_DEVICES="${GPU0}" PYTHONPATH=kill_tests/path2_games \
    python kill_tests/path2_games/imperfect_info_nash.py \
    --out_json kill_tests/results/path2a_nash_exploitability.json \
    > kill_tests/results/path2a.log 2>&1 &
  PID_A=$!

  CUDA_VISIBLE_DEVICES="${GPU1}" PYTHONPATH=kill_tests/path2_games \
    python kill_tests/path2_games/minimax_tactics.py \
    --out_json kill_tests/results/path2b_minimax_tactics.json \
    > kill_tests/results/path2b.log 2>&1 &
  PID_B=$!

  wait "${PID_A}"
  wait "${PID_B}"
  echo "=== Path 2A Log Tail ==="
  tail -n 35 kill_tests/results/path2a.log
  echo "=== Path 2B Log Tail ==="
  tail -n 25 kill_tests/results/path2b.log
else
  CUDA_VISIBLE_DEVICES="${GPU0}" PYTHONPATH=kill_tests/path2_games \
    python kill_tests/path2_games/imperfect_info_nash.py \
    --out_json kill_tests/results/path2a_nash_exploitability.json
  CUDA_VISIBLE_DEVICES="${GPU0}" PYTHONPATH=kill_tests/path2_games \
    python kill_tests/path2_games/minimax_tactics.py \
    --out_json kill_tests/results/path2b_minimax_tactics.json
fi

echo "Path 2 Kill Tests complete! Results in kill_tests/results/path2a_nash_exploitability.json and path2b_minimax_tactics.json"
