#!/usr/bin/env python3
"""
Compile and run `gen_connect4_puzzles.cpp` to build a clean, deduplicated Connect-4
forced-win tactics dataset (`<= 5` plies train -> strict OOD `7` and `9` plies test).
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import time
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Connect-4 Forced-Win Tactics Dataset")
    parser.add_argument("--out_dir", type=str, default="experiments/connect4_tactics/data")
    parser.add_argument("--n_p1", type=int, default=22000)
    parser.add_argument("--n_p3", type=int, default=58000)
    parser.add_argument("--n_p5", type=int, default=78000)
    parser.add_argument("--n_p7", type=int, default=3000)
    parser.add_argument("--n_p9", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    src_dir = os.path.dirname(os.path.abspath(__file__))
    cpp_path = os.path.join(src_dir, "gen_connect4_puzzles.cpp")
    bin_path = os.path.join(args.out_dir, "gen_connect4_puzzles")
    raw_path = os.path.join(args.out_dir, "raw_puzzles.bin")

    t0 = time.time()
    print(f"[Connect-4] Compiling {cpp_path} -> {bin_path}")
    subprocess.run(["g++", "-O3", "-std=c++17", "-pthread", cpp_path, "-o", bin_path], check=True)

    print(f"[Connect-4] Generating puzzles with {args.threads} threads...")
    subprocess.run(
        [
            bin_path,
            raw_path,
            str(args.n_p1),
            str(args.n_p3),
            str(args.n_p5),
            str(args.n_p7),
            str(args.n_p9),
            str(args.threads),
            str(args.seed),
        ],
        check=True,
    )

    with open(raw_path, "rb") as f:
        n_rec = struct.unpack("<I", f.read(4))[0]
        raw = np.frombuffer(f.read(n_rec * 52), dtype=np.uint8).reshape(n_rec, 52)

    boards = raw[:, :42].copy()
    pvs = raw[:, 42:51].view(np.int8).copy()
    plies = raw[:, 51].copy()

    rng = np.random.default_rng(args.seed)
    by_p = {}
    for p in (1, 3, 5, 7, 9):
        idx = np.where(plies == p)[0]
        rng.shuffle(idx)
        by_p[p] = idx

    # Hold out 3000 ID-Short (1500 p1 + 1500 p3) and 3000 ID-Med (p5)
    n_test_p1 = min(1500, len(by_p[1]) // 4)
    n_test_p3 = min(1500, len(by_p[3]) // 4)
    n_test_p5 = min(3000, len(by_p[5]) // 4)

    id_short_idx = np.concatenate([by_p[1][:n_test_p1], by_p[3][:n_test_p3]])
    id_med_idx = by_p[5][:n_test_p5]
    train_idx = np.concatenate([by_p[1][n_test_p1:], by_p[3][n_test_p3:], by_p[5][n_test_p5:]])
    rng.shuffle(train_idx)

    splits = {
        "train": train_idx,
        "test_id_short": id_short_idx,
        "test_id_med": id_med_idx,
        "test_ood_win4": by_p[7],
        "test_ood_win5": by_p[9],
    }
    for name, idx in splits.items():
        fp = os.path.join(args.out_dir, f"{name}.npz")
        np.savez_compressed(fp, boards=boards[idx], pv_moves=pvs[idx], win_plies=plies[idx])
        print(f"  Saved {fp}: N={len(idx)}")

    os.remove(raw_path)
    print(f"[Connect-4] Dataset built in {(time.time() - t0):.1f}s.")


if __name__ == "__main__":
    main()
