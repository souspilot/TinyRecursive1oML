#!/usr/bin/env python3
"""
Build `train_random_legal.npz`: 0% Stockfish p2..p5, 0% Teacher!
Keeps ground-truth root move `p1` from `train.npz` and rolls out purely random
legal moves on alternating turns `t = 2, 3, 4, 5` in `python-chess`.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple

import chess
import numpy as np

from eval_deep_chess import find_legal_move_from_code, tokens_to_board


def _worker(args: Tuple[np.ndarray, np.ndarray, int]) -> np.ndarray:
    boards_chunk, p1_chunk, seed = args
    rng = random.Random(seed)
    n = boards_chunk.shape[0]
    out = np.full((n, 8), -1, dtype=np.int16)
    out[:, 0] = p1_chunk
    for i in range(n):
        b = tokens_to_board(boards_chunk[i])
        mv1 = find_legal_move_from_code(b, int(p1_chunk[i]))
        if mv1 is None:
            continue
        b.push(mv1)
        for col in (1, 2, 3, 4):
            if b.is_game_over():
                break
            legal = list(b.legal_moves)
            if not legal:
                break
            mv = rng.choice(legal)
            out[i, col] = mv.from_square * 64 + mv.to_square
            b.push(mv)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Random-Legal-Move Alternating PV Dataset")
    parser.add_argument("--data_dir", type=str, default="experiments/chess_tactics/data")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    d = np.load(os.path.join(args.data_dir, "train.npz"))
    boards = d["boards"]
    p1 = d["pv_moves"][:, 0]
    n = boards.shape[0]
    chunks = np.array_split(np.arange(n), max(1, args.workers * 4))
    tasks = [(boards[idx], p1[idx], args.seed + k) for k, idx in enumerate(chunks)]

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        parts = list(ex.map(_worker, tasks))
    pv_rand = np.concatenate(parts, axis=0)

    out_fp = os.path.join(args.data_dir, "train_random_legal.npz")
    np.savez_compressed(out_fp, boards=boards, pv_moves=pv_rand)
    print(f"[RandomLegal] Saved {out_fp} (N={n}) in {(time.time()-t0):.1f}s.", flush=True)


if __name__ == "__main__":
    main()
