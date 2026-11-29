#!/bin/bash
# Run this ONCE on a machine/login node WITH internet access before submitting compute-node jobs.
#
# What it prepares:
#   1. Verifies/installs `transformers` (only extra Python package needed beyond `requirements.txt`;
#      `open_spiel` is NOT required because Path 2 ships exact native EFG + Hex solvers).
#   2. Downloads `tomg-group-umd/huginn-0125` (~7 GB safetensors + custom Raven modeling code) into
#      `kill_tests/assets/huginn-0125` so compute nodes run 100% offline (`local_files_only=True`).
#   3. Pre-builds and caches the deterministic Countdown (Path 1B) and 4x4 Tactical Hex (Path 2B)
#      datasets on CPU (~30-60 seconds total) so GPU jobs spend 0 minutes waiting on data generation.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[1/3] Checking `transformers` and `huggingface_hub`..."
python -c "import transformers" 2>/dev/null || pip install "transformers>=4.46.0"

echo "[2/3] Downloading tomg-group-umd/huginn-0125 -> kill_tests/assets/huginn-0125 ..."
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="tomg-group-umd/huginn-0125",
    local_dir="kill_tests/assets/huginn-0125",
    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
)
print("Downloaded tomg-group-umd/huginn-0125 successfully.")
PY

echo "[3/3] Pre-building deterministic Countdown & Tactical Hex datasets on CPU..."
python - <<'PY'
import sys
sys.path.insert(0, "kill_tests/path1_llm")
sys.path.insert(0, "kill_tests/path2_games")
from tasks import build_countdown_dataset
from hex_tactics_data import build_hex_tactics_dataset

cd = build_countdown_dataset(
    num_train=24000, num_val=256, num_test=512, seed=42, cache_path="kill_tests/assets/countdown_multi.json"
)
print(f"Cached Countdown dataset: train={len(cd['train'])}, val={len(cd['val'])}, test={len(cd['test'])}")

hx = build_hex_tactics_dataset(
    size=4, num_train=12000, num_test_id=600, num_test_ood=400, seed=42, cache_path="kill_tests/assets/hex4_tactics.json"
)
print(f"Cached Hex-4x4 dataset: train={len(hx['train'])}, test_id={len(hx['test_id'])}, test_ood={len(hx['test_ood_deep'])}")
PY

echo "All assets cached in kill_tests/assets/. Ready to submit run_path1.sh and run_path2.sh!"
