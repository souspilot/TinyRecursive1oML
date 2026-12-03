#!/usr/bin/env python3
"""
Bootstrapped Self-Play PV Generator (0% Stockfish p2..p5 Supervision!):
  1. Loads `train.npz` (600k puzzles) and a ROOT-ONLY checkpoint (`chess_looped_4l_width_seed42_best.pt`,
     which has NEVER seen `p2..p5`).
  2. Plays the ground-truth root move `p1` on each puzzle, then rolls out `looped_4l_width` against
     itself for plies `t = 2, 3, 4, 5` with `python-chess` legal-move masking (canonicalizing Black's
     turns via `board.mirror()` and un-mirroring the move back to the ply-0 White-up coordinate frame!).
  3. Saves TWO clean training `.npz` datasets:
       - `train_selfplay_raw.npz`  : keeps ALL legal self-play `m2..m5`
       - `train_selfplay_mate.npz` : verifier-filtered — keeps `m2..m5` ONLY when the self-play line
                                     actually ends in checkmate by White (otherwise masks `m2..m5 = -1`,
                                     retaining 100% of root `p1`).
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Tuple

import chess
import numpy as np
import torch

from eval_deep_chess import find_legal_move_from_code, legal_move_codes_mask, tokens_to_board
from train_chess_tactics import build_chess_model


PIECE_TO_TOK = {
    "P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6,
    "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12,
}


def board_to_canonical_tokens(board: chess.Board) -> Tuple[np.ndarray, bool]:
    """Encode `board` as 69 canonical White-to-move tokens. Returns `(toks[69], mirrored)`."""
    mirrored = board.turn == chess.BLACK
    b = board.mirror() if mirrored else board
    toks = np.zeros(69, dtype=np.uint8)
    for sq, pc in b.piece_map().items():
        toks[sq] = PIECE_TO_TOK[pc.symbol()]
    toks[64] = 14 if (b.castling_rights & chess.BB_H1) else 13
    toks[65] = 14 if (b.castling_rights & chess.BB_A1) else 13
    toks[66] = 14 if (b.castling_rights & chess.BB_H8) else 13
    toks[67] = 14 if (b.castling_rights & chess.BB_A8) else 13
    if b.ep_square is not None and 40 <= b.ep_square <= 47:
        toks[68] = 16 + (b.ep_square - 40)
    else:
        toks[68] = 15
    return toks, mirrored


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bootstrapped Self-Play PV Datasets")
    parser.add_argument("--data_dir", type=str, default="experiments/chess_tactics/data")
    parser.add_argument("--ckpt", type=str, default="experiments/chess_tactics/results/chess_looped_4l_width_seed42_best.pt")
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--loops", type=int, default=6)
    parser.add_argument("--max_puzzles", type=int, default=0, help="0 = all puzzles in train.npz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda"
    t0 = time.time()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = blob["arch"]
    sd = blob["state_dict"]
    d_model = int(sd["emb.weight"].shape[1])
    mlp_hidden = int(sd[next(k for k in sd if k.endswith(".mlp.w1.weight"))].shape[0])
    model = build_chess_model(arch, d_model=d_model, n_heads=8, mlp_hidden=mlp_hidden).to(device)
    model.load_state_dict(sd)
    model.eval()
    print(f"[SelfPlay] Loaded {args.ckpt} ({arch}, d={d_model}) on {device}", flush=True)

    train_fp = os.path.join(args.data_dir, "train.npz")
    d = np.load(train_fp)
    boards_np = d["boards"]
    pv_orig = d["pv_moves"]
    n_total = boards_np.shape[0] if args.max_puzzles <= 0 else min(args.max_puzzles, boards_np.shape[0])
    boards_np = boards_np[:n_total]
    pv_orig = pv_orig[:n_total]

    pv_raw = np.full((n_total, 8), -1, dtype=np.int16)
    pv_mate = np.full((n_total, 8), -1, dtype=np.int16)
    pv_raw[:, 0] = pv_orig[:, 0]
    pv_mate[:, 0] = pv_orig[:, 0]

    n_mate_verified = 0
    n_mate_gt1 = 0  # multi-ply checkmates (>=3 plies) verified by self-play

    for s in range(0, n_total, args.batch_size):
        e = min(n_total, s + args.batch_size)
        bsz = e - s

        # Initialize python-chess boards and apply ground-truth root move p1
        active_boards: List[chess.Board | None] = []
        reached_white_mate = [False] * bsz
        for i in range(bsz):
            b = tokens_to_board(boards_np[s + i])
            mv1 = find_legal_move_from_code(b, int(pv_orig[s + i, 0]))
            if mv1 is None:
                active_boards.append(None)
                continue
            b.push(mv1)
            if b.is_checkmate():
                reached_white_mate[i] = True
                active_boards.append(None)
            elif b.is_game_over():
                active_boards.append(None)
            else:
                active_boards.append(b)

        # Roll out self-play for plies t = 2, 3, 4, 5 (col = 1, 2, 3, 4)
        for col in (1, 2, 3, 4):
            live_idx = [i for i, b in enumerate(active_boards) if b is not None]
            if not live_idx:
                break
            toks_batch = np.zeros((len(live_idx), 69), dtype=np.int64)
            mirrored_flags = np.zeros(len(live_idx), dtype=bool)
            for k, i in enumerate(live_idx):
                tk, mir = board_to_canonical_tokens(active_boards[i])  # type: ignore[arg-type]
                toks_batch[k] = tk
                mirrored_flags[k] = mir

            xb = torch.from_numpy(toks_batch).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, _ = model(xb, loops=args.loops, return_aux=False)
            logits_np = logits.float().cpu().numpy()

            for k, i in enumerate(live_idx):
                b = active_boards[i]
                assert b is not None
                b_canon = b.mirror() if mirrored_flags[k] else b
                lmask = legal_move_codes_mask(b_canon)
                if not lmask.any():
                    active_boards[i] = None
                    continue
                masked_lg = np.where(lmask, logits_np[k], -1e9)
                canon_code = int(masked_lg.argmax())
                f_c, t_c = divmod(canon_code, 64)
                if mirrored_flags[k]:
                    orig_code = chess.square_mirror(f_c) * 64 + chess.square_mirror(t_c)
                else:
                    orig_code = canon_code
                mv = find_legal_move_from_code(b, orig_code)
                if mv is None:
                    active_boards[i] = None
                    continue
                pv_raw[s + i, col] = orig_code
                b.push(mv)
                if b.is_checkmate():
                    # White delivered checkmate iff `col` is even (ply 3 = col 2, ply 5 = col 4)
                    if col % 2 == 0:
                        reached_white_mate[i] = True
                    active_boards[i] = None
                elif b.is_game_over():
                    active_boards[i] = None

        for i in range(bsz):
            if reached_white_mate[i]:
                n_mate_verified += 1
                pv_mate[s + i, 1:5] = pv_raw[s + i, 1:5]
                if pv_raw[s + i, 2] >= 0:
                    n_mate_gt1 += 1

        if (e % 100000 < args.batch_size) or e == n_total:
            print(
                f"  [SelfPlay] {e}/{n_total} ({(time.time()-t0)/60.0:.1f}m) | "
                f"verified_mates={n_mate_verified} ({100.0*n_mate_verified/e:.1f}%, multi-ply={n_mate_gt1})",
                flush=True,
            )

    raw_fp = os.path.join(args.data_dir, "train_selfplay_raw.npz")
    mate_fp = os.path.join(args.data_dir, "train_selfplay_mate.npz")
    np.savez_compressed(raw_fp, boards=boards_np, pv_moves=pv_raw)
    np.savez_compressed(mate_fp, boards=boards_np, pv_moves=pv_mate)
    print(f"[SelfPlay] Saved {raw_fp} and {mate_fp} in {(time.time()-t0)/60.0:.1f}m.", flush=True)


if __name__ == "__main__":
    main()
