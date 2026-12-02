#!/usr/bin/env python3
"""
Zero-Training Deep Evaluation on Saved Chess Tactics Checkpoints (`*_best.pt`):

Evaluates all saved checkpoints in `--results_dir` (~3-5 min total on 1 A100) on three metrics:
  1. Legal-Masked Opening-Move Top-1 Accuracy (%) & Illegal-Move Rate (%) across all 4 test splits.
  2. Full-Puzzle Multi-Move Solve Rate (%): plays out the entire puzzle interactively
     (`model m_1 -> opp m_2 -> model m_3 -> opp m_4 -> ...`), counting a puzzle solved only if
     every solver move matches the Stockfish PV (or delivers immediate checkmate!).
  3. Unseen-Ply Latent Probing (`ply_head` Top-1 / Top-3 accuracy at loops `t = 1..8` on `OOD-Mate4`
     and `OOD-Mate5+`), testing whether `looped_4l_pv_noturn` / `looped_4l_ply` genuinely simulate
     deeper unseen plies (`t = 6, 7, 8`) in latent space!
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from build_lichess_dataset import encode_board_canonical
from train_chess_tactics import build_chess_model, load_npz_split


TOK_TO_PIECE = {
    1: ("P", True), 2: ("N", True), 3: ("B", True), 4: ("R", True), 5: ("Q", True), 6: ("K", True),
    7: ("p", False), 8: ("n", False), 9: ("b", False), 10: ("r", False), 11: ("q", False), 12: ("k", False),
}


def tokens_to_board(toks: np.ndarray) -> "chess.Board":
    """Reconstruct exact canonical `chess.Board` (White always to move) from 69 uint8 tokens."""
    import chess

    board = chess.Board.empty()
    board.turn = chess.WHITE
    for sq in range(64):
        v = int(toks[sq])
        if v in TOK_TO_PIECE:
            sym, _ = TOK_TO_PIECE[v]
            board.set_piece_at(sq, chess.Piece.from_symbol(sym))

    castling = 0
    if int(toks[64]) == 14:
        castling |= chess.BB_H1
    if int(toks[65]) == 14:
        castling |= chess.BB_A1
    if int(toks[66]) == 14:
        castling |= chess.BB_H8
    if int(toks[67]) == 14:
        castling |= chess.BB_A8
    board.castling_rights = castling

    ep_tok = int(toks[68])
    if 16 <= ep_tok <= 23:
        board.ep_square = 40 + (ep_tok - 16)  # rank 6 (0-indexed rank 5 = sq 40..47) for White to move
    return board


def find_legal_move_from_code(board: "chess.Board", code: int) -> Optional["chess.Move"]:
    """Map canonical `from_sq * 64 + to_sq` to a legal `chess.Move` (defaulting to queen promotion)."""
    import chess

    f_sq, t_sq = divmod(code, 64)
    # Check queen promotion first if pawn reaches last rank
    mv_q = chess.Move(f_sq, t_sq, promotion=chess.QUEEN)
    if mv_q in board.legal_moves:
        return mv_q
    mv = chess.Move(f_sq, t_sq)
    if mv in board.legal_moves:
        return mv
    for cand in board.legal_moves:
        if cand.from_square == f_sq and cand.to_square == t_sq:
            return cand
    return None


def legal_move_codes_mask(board: "chess.Board") -> np.ndarray:
    mask = np.zeros(4096, dtype=bool)
    for mv in board.legal_moves:
        mask[mv.from_square * 64 + mv.to_square] = True
    return mask


@torch.no_grad()
def evaluate_opening_and_full_puzzle(
    model: torch.nn.Module,
    boards_np: np.ndarray,
    pv_np: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype,
    loops: int = 8,
    max_puzzles: int = 2000,
    batch_size: int = 512,
) -> Dict[str, float]:
    """
    Evaluate:
      - `raw_top1`      : raw argmax opening move accuracy
      - `legal_top1`    : legal-masked opening move accuracy
      - `illegal_rate`  : fraction of raw argmax opening predictions that are illegal chess moves
      - `full_solve`    : full multi-move interactive solve rate (every solver move in PV correct or mate!)
    """
    model.eval()
    n = min(max_puzzles, boards_np.shape[0])
    use_amp = device.type == "cuda"

    # 1. Batched opening-move predictions + legal masking
    raw_preds = np.zeros(n, dtype=np.int64)
    legal_preds = np.zeros(n, dtype=np.int64)
    illegal_cnt = 0

    chess_boards = [tokens_to_board(boards_np[i]) for i in range(n)]
    legal_masks = np.stack([legal_move_codes_mask(b) for b in chess_boards], axis=0)  # [N, 4096]

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = torch.from_numpy(boards_np[s:e].astype(np.int64)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lg, _ = model(xb, loops=loops, grad_loops=0, return_aux=False)
        lg_f = lg.float()
        rp = lg_f.argmax(dim=-1).cpu().numpy()
        raw_preds[s:e] = rp

        lm = torch.from_numpy(legal_masks[s:e]).to(device)
        lp = lg_f.masked_fill(~lm, -1e9).argmax(dim=-1).cpu().numpy()
        legal_preds[s:e] = lp
        for i_loc in range(e - s):
            if not legal_masks[s + i_loc, rp[i_loc]]:
                illegal_cnt += 1

    y0 = pv_np[:n, 0]
    raw_top1 = float((raw_preds == y0).mean())
    legal_top1 = float((legal_preds == y0).mean())
    illegal_rate = illegal_cnt / max(1, n)

    # 2. Interactive batched multi-move rollout across all solver plies (0, 2, 4, 6)
    # Track active puzzles still alive after each solver ply
    solved = np.zeros(n, dtype=bool)
    alive: List[Tuple[int, "chess.Board", int]] = []  # (orig_idx, board, next_ply_idx)

    for i in range(n):
        b = chess_boards[i].copy()
        pred_code = int(legal_preds[i])
        gt_code = int(pv_np[i, 0])
        mv_pred = find_legal_move_from_code(b, pred_code)
        if mv_pred is None:
            continue
        b.push(mv_pred)
        if b.is_checkmate():
            solved[i] = True
            continue
        if pred_code != gt_code:
            continue
        # Check if puzzle ends after ply 0 or has opponent reply at ply 1
        if pv_np[i, 1] < 0:
            solved[i] = True
            continue
        opp_mv = find_legal_move_from_code(b, int(pv_np[i, 1]))
        if opp_mv is None:
            solved[i] = True
            continue
        b.push(opp_mv)
        if pv_np[i, 2] < 0:
            solved[i] = True
        else:
            alive.append((i, b, 2))

    # Continue for deeper solver plies: ply_idx = 2, 4, 6
    while alive:
        tok_batch = np.stack([encode_board_canonical(b)[0] for _, b, _ in alive], axis=0)
        lmask_batch = np.stack([legal_move_codes_mask(b) for _, b, _ in alive], axis=0)
        preds_step = np.zeros(len(alive), dtype=np.int64)

        for s in range(0, len(alive), batch_size):
            e = min(len(alive), s + batch_size)
            xb = torch.from_numpy(tok_batch[s:e].astype(np.int64)).to(device)
            lm = torch.from_numpy(lmask_batch[s:e]).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                lg, _ = model(xb, loops=loops, grad_loops=0, return_aux=False)
            preds_step[s:e] = lg.float().masked_fill(~lm, -1e9).argmax(dim=-1).cpu().numpy()

        next_alive: List[Tuple[int, "chess.Board", int]] = []
        for loc_i, (orig_i, b, ply_idx) in enumerate(alive):
            pred_code = int(preds_step[loc_i])
            gt_code = int(pv_np[orig_i, ply_idx])
            mv_pred = find_legal_move_from_code(b, pred_code)
            if mv_pred is None:
                continue
            b.push(mv_pred)
            if b.is_checkmate():
                solved[orig_i] = True
                continue
            if pred_code != gt_code:
                continue
            if ply_idx + 1 >= pv_np.shape[1] or pv_np[orig_i, ply_idx + 1] < 0:
                solved[orig_i] = True
                continue
            opp_mv = find_legal_move_from_code(b, int(pv_np[orig_i, ply_idx + 1]))
            if opp_mv is None:
                solved[orig_i] = True
                continue
            b.push(opp_mv)
            if ply_idx + 2 >= pv_np.shape[1] or pv_np[orig_i, ply_idx + 2] < 0:
                solved[orig_i] = True
            else:
                next_alive.append((orig_i, b, ply_idx + 2))
        alive = next_alive

    return {
        "raw_top1": raw_top1,
        "legal_top1": legal_top1,
        "illegal_rate": illegal_rate,
        "full_solve": float(solved.mean()),
    }


@torch.no_grad()
def probe_ply_head(
    model: torch.nn.Module,
    boards_np: np.ndarray,
    pv_np: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_puzzles: int = 2000,
    batch_size: int = 512,
) -> Dict[str, Dict[str, float]]:
    """
    Probe `ply_head` (for looped PV models) or `pv_heads` (for `unlooped_12l_pv`) across plies `t = 1..8`
    on OOD deep puzzles, measuring Top-1 and Top-3 accuracy on BOTH seen plies (1..5) and UNSEEN plies (6..8)!
    """
    model.eval()
    n = min(max_puzzles, boards_np.shape[0])
    use_amp = device.type == "cuda"

    top1_ok = {p: 0 for p in range(8)}
    top3_ok = {p: 0 for p in range(8)}
    totals = {p: 0 for p in range(8)}

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = torch.from_numpy(boards_np[s:e].astype(np.int64)).to(device)
        pvb = torch.from_numpy(pv_np[s:e].astype(np.int64)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            # Pass grad_loops=8 so aux_outputs are collected at EVERY loop t=1..8 during inference!
            _, aux_list = model(xb, loops=8, grad_loops=8, return_aux=True)
        for ply_col, lg in aux_list:
            if ply_col >= 8:
                continue
            tgt = pvb[:, ply_col]
            valid = tgt >= 0
            if not bool(valid.any()):
                continue
            lg_v = lg.float()[valid]
            t_v = tgt[valid]
            t3 = lg_v.topk(3, dim=-1).indices
            top1_ok[ply_col] += int((t3[:, 0] == t_v).sum().item())
            top3_ok[ply_col] += int((t3 == t_v.unsqueeze(1)).any(dim=1).sum().item())
            totals[ply_col] += int(valid.sum().item())

    out: Dict[str, Dict[str, float]] = {}
    for p in range(8):
        if totals[p] > 0:
            out[f"ply_{p+1}"] = {
                "top1": top1_ok[p] / totals[p],
                "top3": top3_ok[p] / totals[p],
                "count": totals[p],
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep Evaluation of Saved Chess Tactics Checkpoints")
    parser.add_argument("--results_dir", type=str, default="experiments/chess_tactics/results")
    parser.add_argument("--data_dir", type=str, default="experiments/chess_tactics/data")
    parser.add_argument("--max_puzzles", type=int, default=2000)
    parser.add_argument("--loops", type=int, default=8)
    parser.add_argument("--out_json", type=str, default="experiments/chess_tactics/results/deep_eval_summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    t0 = time.time()

    splits = {}
    for sname in ("test_id_short", "test_id_med", "test_ood_mate4", "test_ood_mate5"):
        b_t, pv_t = load_npz_split(os.path.join(args.data_dir, f"{sname}.npz"))
        splits[sname] = (b_t.numpy(), pv_t.numpy())

    ckpts = sorted(glob.glob(os.path.join(args.results_dir, "chess_*_best.pt")))
    if not ckpts:
        print(f"No *_best.pt checkpoints found in {args.results_dir}")
        return

    all_res: Dict[str, Dict] = {}
    by_arch: Dict[str, List[Dict]] = {}

    for ckpt_fp in ckpts:
        tag = os.path.basename(ckpt_fp).replace("_best.pt", "")
        blob = torch.load(ckpt_fp, map_location="cpu", weights_only=False)
        arch = blob["arch"]
        # Infer d_model from embedding shape so both 7.6M (d=384) and 21.5M (d=640) checkpoints load cleanly
        d_model = int(blob["state_dict"]["emb.weight"].shape[1])
        mlp_hidden = int(blob["state_dict"][next(k for k in blob["state_dict"] if k.endswith(".mlp.w1.weight"))].shape[0])
        model = build_chess_model(arch, d_model=d_model, n_heads=8, mlp_hidden=mlp_hidden).to(device)
        model.load_state_dict(blob["state_dict"])

        ev_loops = 3 if arch.startswith("unlooped") else args.loops
        split_res = {}
        for sname, (b_np, pv_np) in splits.items():
            split_res[sname] = evaluate_opening_and_full_puzzle(
                model, b_np, pv_np, device, amp_dtype, loops=ev_loops, max_puzzles=args.max_puzzles
            )

        ply_probe = {}
        if arch in ("unlooped_12l_pv", "unlooped_12l_pv_final", "unlooped_20l_pv", "unlooped_12l_cot_think", "ebr_4l_pv", "looped_4l_pv_noturn", "looped_4l_ply"):
            ply_probe["ood_mate4"] = probe_ply_head(
                model, splits["test_ood_mate4"][0], splits["test_ood_mate4"][1], device, amp_dtype, max_puzzles=args.max_puzzles
            )
            ply_probe["ood_mate5"] = probe_ply_head(
                model, splits["test_ood_mate5"][0], splits["test_ood_mate5"][1], device, amp_dtype, max_puzzles=args.max_puzzles
            )

        rec = {"arch": arch, "d_model": d_model, "step": blob.get("step", -1), "splits": split_res, "ply_probe": ply_probe}
        all_res[tag] = rec
        by_arch.setdefault(f"{arch}_d{d_model}", []).append(rec)
        print(
            f"  [{tag:<30}] "
            f"Mate4 Legal={100*split_res['test_ood_mate4']['legal_top1']:.1f}% "
            f"FullSolve={100*split_res['test_ood_mate4']['full_solve']:.1f}% | "
            f"Mate5+ Legal={100*split_res['test_ood_mate5']['legal_top1']:.1f}% "
            f"FullSolve={100*split_res['test_ood_mate5']['full_solve']:.1f}% | "
            f"Illegal={100*split_res['test_ood_mate4']['illegal_rate']:.2f}%"
        )

    print("\n" + "=" * 116)
    print(f"DEEP CHESS EVAL SUMMARY (N={args.max_puzzles}/split, T={args.loops} for looped) — FULL MULTI-MOVE CHECKMATE SOLVE RATE")
    print("=" * 116)
    print(
        f"{'Arch':<24} {'Seeds':>5} | {'ID-Med Legal':>12} {'ID-Med Full':>12} | "
        f"{'Mate4 Legal':>11} {'Mate4 Full':>11} | {'Mate5+ Legal':>12} {'Mate5+ Full':>12} | {'Illegal%':>8}"
    )
    print("-" * 116)
    for k_arch, rows in sorted(by_arch.items()):
        def av(sp: str, m: str) -> float:
            return 100.0 * sum(r["splits"][sp][m] for r in rows) / len(rows)

        print(
            f"{k_arch:<24} {len(rows):>5d} | {av('test_id_med','legal_top1'):>11.1f}% {av('test_id_med','full_solve'):>11.1f}% | "
            f"{av('test_ood_mate4','legal_top1'):>10.1f}% {av('test_ood_mate4','full_solve'):>10.1f}% | "
            f"{av('test_ood_mate5','legal_top1'):>11.1f}% {av('test_ood_mate5','full_solve'):>11.1f}% | "
            f"{av('test_ood_mate4','illegal_rate'):>7.2f}%"
        )
    print("=" * 116)

    print("\n=== UNSEEN-PLY LATENT PROBE (OOD-Mate5+ Top-1 / Top-3 accuracy per ply t=1..8; plies 6..8 NEVER trained!) ===")
    for k_arch, rows in sorted(by_arch.items()):
        if not rows[0]["ply_probe"]:
            continue
        parts = []
        for p in range(1, 9):
            pk = f"ply_{p}"
            if pk in rows[0]["ply_probe"]["ood_mate5"]:
                t1 = 100.0 * sum(r["ply_probe"]["ood_mate5"][pk]["top1"] for r in rows) / len(rows)
                t3 = 100.0 * sum(r["ply_probe"]["ood_mate5"][pk]["top3"] for r in rows) / len(rows)
                parts.append(f"p{p}:{t1:.1f}/{t3:.1f}%")
        print(f"  {k_arch:<24} | " + "  ".join(parts))

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"elapsed_min": round((time.time() - t0) / 60.0, 2), "checkpoints": all_res}, f, indent=2)
    print(f"\nSaved {args.out_json} in {(time.time()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
