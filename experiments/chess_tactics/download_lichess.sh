#!/bin/bash
# Run ONCE on a login node WITH internet access (~3-5 min total).
# Downloads the official Lichess puzzle DB (~260 MB) and builds compact offline .npz splits:
#   - train.npz          (600,000 puzzles, 1..3 solver moves / 2..6 plies)
#   - test_id_short.npz  (5,000 puzzles, 1..2 solver moves)
#   - test_id_med.npz    (5,000 puzzles, 3 solver moves / mateIn3)
#   - test_ood_mate4.npz (5,000 OOD forced mateIn4 puzzles, 7 plies)
#   - test_ood_mate5.npz (5,000 OOD mateIn5 + veryLong puzzles, 9+ plies)
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_DIR="experiments/chess_tactics/data"
mkdir -p "${DATA_DIR}"

echo "[1/3] Checking python-chess and zstandard..."
python -c "import chess, zstandard" 2>/dev/null || pip install python-chess zstandard

ZST="${DATA_DIR}/lichess_db_puzzle.csv.zst"
if [ ! -f "${ZST}" ]; then
  echo "[2/3] Downloading official Lichess puzzle DB (~260 MB)..."
  curl -L -o "${ZST}" "https://database.lichess.org/lichess_db_puzzle.csv.zst"
else
  echo "[2/3] ${ZST} already exists, skipping download."
fi

if [ ! -f "${DATA_DIR}/train.npz" ]; then
  echo "[3/3] Building canonical NPZ splits (600k train + 4x5k test)..."
  python experiments/chess_tactics/build_lichess_dataset.py \
    --input "${ZST}" \
    --out_dir "${DATA_DIR}" \
    --num_train 600000 \
    --num_test_each 5000
else
  echo "[3/3] ${DATA_DIR}/train.npz already exists, skipping build."
fi

echo "Lichess Chess Tactics datasets ready in ${DATA_DIR}/!"
