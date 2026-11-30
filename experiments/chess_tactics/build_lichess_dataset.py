#!/usr/bin/env python3
"""
Build compact binary datasets from the official Lichess Puzzle Database (`lichess_db_puzzle.csv.zst`).

Strict OOD Depth Extrapolation Split:
  - `train`             : 600,000 puzzles with 1..3 solver moves (`2..6` plies: `short`, `mateIn1..3`),
                          EXCLUDING `mateIn4`, `mateIn5`, `veryLong`, and `>3` solver moves!
  - `test_id_short`     : 5,000 held-out puzzles with 1..2 solver moves (`mateIn1..2` / `short`)
  - `test_id_med`       : 5,000 held-out puzzles with 3 solver moves (`mateIn3` / `long`)
  - `test_ood_mate4`    : 5,000 OOD forced `mateIn4` puzzles (7 plies — NEVER seen in training!)
  - `test_ood_mate5`    : 5,000 OOD `mateIn5` + `veryLong` puzzles (9+ plies — NEVER seen in training!)

Board & Action Canonicalization (AlphaZero / Ruoss et al. ChessBench convention):
  - Applies `moves[0]` (opponent's setup move) to `FEN` so the active solver is to move.
  - When Black is to move, mirrors board vertically (`sq -> sq ^ 56`) and swaps piece colors so
    the active player ALWAYS moves upward as "Own" pieces (tokens 1..6) vs "Opp" pieces (tokens 7..12).
  - Sequence length = 69 tokens:
      * 0..63  : squares `a1..h8` (0=empty, 1..6=own P,N,B,R,Q,K, 7..12=opp P,N,B,R,Q,K)
      * 64..67 : castling rights (`own_K, own_Q, opp_K, opp_Q`, encoded as 13=no, 14=yes)
      * 68     : en-passant file (15=none, 16..23=files a..h)
  - Targets:
      * `pv_moves` [N, 8]: canonical `from_sq * 64 + to_sq` (`0..4095`, or `-1` if PV shorter than 8 plies)
        for `moves[1], moves[2], ..., moves[8]` (`MAX, MIN, MAX, MIN, ...`)!
      * `root_move` = `pv_moves[:, 0]` (`moves[1]`, the solver's winning opening move).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


PIECE_MAP_WHITE = {
    "P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6,
    "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12,
}
PIECE_MAP_BLACK = {
    "p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6,
    "P": 7, "N": 8, "B": 9, "R": 10, "Q": 11, "K": 12,
}


def encode_board_canonical(board: "chess.Board") -> Tuple[np.ndarray, bool]:
    """Encode `chess.Board` into 69 uint8 tokens from the active player's upward perspective."""
    import chess

    flip = board.turn == chess.BLACK
    pmap = PIECE_MAP_BLACK if flip else PIECE_MAP_WHITE
    toks = np.zeros(69, dtype=np.uint8)

    for sq, piece in board.piece_map().items():
        csq = (sq ^ 56) if flip else sq
        toks[csq] = pmap[piece.symbol()]

    if not flip:
        c_own_k = board.has_kingside_castling_rights(chess.WHITE)
        c_own_q = board.has_queenside_castling_rights(chess.WHITE)
        c_opp_k = board.has_kingside_castling_rights(chess.BLACK)
        c_opp_q = board.has_queenside_castling_rights(chess.BLACK)
    else:
        c_own_k = board.has_kingside_castling_rights(chess.BLACK)
        c_own_q = board.has_queenside_castling_rights(chess.BLACK)
        c_opp_k = board.has_kingside_castling_rights(chess.WHITE)
        c_opp_q = board.has_queenside_castling_rights(chess.WHITE)

    toks[64] = 14 if c_own_k else 13
    toks[65] = 14 if c_own_q else 13
    toks[66] = 14 if c_opp_k else 13
    toks[67] = 14 if c_opp_q else 13

    if board.ep_square is not None:
        toks[68] = 16 + chess.square_file(board.ep_square)
    else:
        toks[68] = 15
    return toks, flip


def encode_uci_move(uci: str, flip: bool) -> int:
    import chess

    mv = chess.Move.from_uci(uci)
    f_sq = (mv.from_square ^ 56) if flip else mv.from_square
    t_sq = (mv.to_square ^ 56) if flip else mv.to_square
    return f_sq * 64 + t_sq


def open_puzzle_csv(path: str):
    if path.endswith(".zst"):
        import zstandard as zstd

        fh = open(path, "rb")
        dctx = zstd.ZstdDecompressor()
        stream = dctx.stream_reader(fh)
        return io.TextIOWrapper(stream, encoding="utf-8", newline=""), fh
    fh = open(path, "r", encoding="utf-8", newline="")
    return fh, fh


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lichess Chess Tactics NPZ splits")
    parser.add_argument("--input", type=str, default="experiments/chess_tactics/data/lichess_db_puzzle.csv.zst")
    parser.add_argument("--out_dir", type=str, default="experiments/chess_tactics/data")
    parser.add_argument("--num_train", type=int, default=600000)
    parser.add_argument("--num_test_each", type=int, default=5000)
    parser.add_argument("--min_rating", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import chess

    t0 = time.time()
    rng = random.Random(args.seed)

    # Collect slightly more than needed for train so we can shuffle and split cleanly
    need_short_total = int(args.num_train * 0.65) + args.num_test_each
    need_med_total = int(args.num_train * 0.35) + args.num_test_each
    need_mate4 = args.num_test_each
    need_mate5 = args.num_test_each

    buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, int, int]]] = {
        "short": [],
        "med": [],
        "ood_mate4": [],
        "ood_mate5": [],
    }
    caps = {
        "short": need_short_total,
        "med": need_med_total,
        "ood_mate4": need_mate4,
        "ood_mate5": need_mate5,
    }

    text_io, raw_fh = open_puzzle_csv(args.input)
    reader = csv.DictReader(text_io)
    scanned = 0

    try:
        for row in reader:
            scanned += 1
            if all(len(buckets[k]) >= caps[k] for k in caps):
                break

            rating = int(row["Rating"])
            if rating < args.min_rating:
                continue
            themes = set(row["Themes"].split())
            moves = row["Moves"].split()
            if len(moves) < 2:
                continue

            # Number of solver moves (moves[1], moves[3], moves[5], ...)
            n_solver_moves = len(moves) // 2

            # Strict separation of OOD deep puzzles vs ID short/med puzzles
            if "mateIn4" in themes:
                bname = "ood_mate4"
            elif "mateIn5" in themes or "veryLong" in themes or n_solver_moves >= 4:
                bname = "ood_mate5"
            elif n_solver_moves == 3 or "mateIn3" in themes:
                bname = "med"
            elif n_solver_moves in (1, 2):
                bname = "short"
            else:
                continue

            if len(buckets[bname]) >= caps[bname]:
                continue

            try:
                board = chess.Board(row["FEN"])
                setup_mv = chess.Move.from_uci(moves[0])
                if setup_mv not in board.legal_moves:
                    continue
                board.push(setup_mv)

                toks, flip = encode_board_canonical(board)
                pv = np.full(8, -1, dtype=np.int16)
                valid_pv = True
                for p_i, uci in enumerate(moves[1:9]):
                    mv = chess.Move.from_uci(uci)
                    if mv not in board.legal_moves:
                        valid_pv = False
                        break
                    pv[p_i] = encode_uci_move(uci, flip)
                    board.push(mv)
                if not valid_pv or pv[0] < 0:
                    continue
            except Exception:
                continue

            buckets[bname].append((toks, pv, rating, len(moves) - 1))

            if scanned % 250000 == 0:
                counts_str = " | ".join(f"{k}={len(buckets[k])}/{caps[k]}" for k in caps)
                print(f"  scanned {scanned:,} rows ({time.time()-t0:.0f}s): {counts_str}", flush=True)
    finally:
        raw_fh.close()

    for k in buckets:
        rng.shuffle(buckets[k])

    test_id_short = buckets["short"][: args.num_test_each]
    test_id_med = buckets["med"][: args.num_test_each]
    train_pool = buckets["short"][args.num_test_each :] + buckets["med"][args.num_test_each :]
    rng.shuffle(train_pool)
    train_pool = train_pool[: args.num_train]

    splits = {
        "train": train_pool,
        "test_id_short": test_id_short,
        "test_id_med": test_id_med,
        "test_ood_mate4": buckets["ood_mate4"][: args.num_test_each],
        "test_ood_mate5": buckets["ood_mate5"][: args.num_test_each],
    }

    os.makedirs(args.out_dir, exist_ok=True)
    meta = {}
    for sname, items in splits.items():
        boards = np.stack([it[0] for it in items], axis=0)  # [N, 69] uint8
        pvs = np.stack([it[1] for it in items], axis=0)  # [N, 8] int16
        ratings = np.array([it[2] for it in items], dtype=np.int16)
        plies = np.array([it[3] for it in items], dtype=np.uint8)
        out_fp = os.path.join(args.out_dir, f"{sname}.npz")
        np.savez(out_fp, boards=boards, pv_moves=pvs, ratings=ratings, plies=plies)
        meta[sname] = {
            "count": int(len(items)),
            "mean_rating": round(float(ratings.mean()), 1),
            "mean_plies": round(float(plies.mean()), 2),
        }
        print(f"Saved {out_fp}: N={len(items):,}, mean_rating={ratings.mean():.0f}, mean_plies={plies.mean():.2f}")

    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Done in {(time.time() - t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
