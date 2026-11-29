"""
Exact 2-Player Hex (`4x4` and `5x5`) Alpha-Beta Minimax Solver & Tactical Trap Benchmark Builder.

Why Tactical Hex for Kill Test 2B:
  1. Defeats CRAM twice over: (a) even terminal win-checking is global path connectivity across a
     hexagonal grid (not pairwise), and (b) choosing a winning move with `k` empty cells requires
     `k`-ply alternating `exists-forall` minimax lookahead over future states absent from the output.
  2. Exposes optimistic rollout failure (`Trap Positions`): we explicitly identify positions that
     have at least one true forced-winning move (`minimax_val == +1`) AND at least one tempting
     "Trap Move" that wins against >= 65% of random opponent replies yet LOSES (`minimax_val == -1`)
     against the opponent's best refutation!
  3. Supports clean out-of-distribution depth extrapolation: train on `4..6` empty cells (4–6 ply
     tactics), evaluate test-time loop scaling (`T = 2, 4, 8, 12, 20`) on `7..8` empty cells!
"""

from __future__ import annotations

from collections import deque
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple


HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))


def check_hex_winner(board: Sequence[int], size: int) -> int:
    """
    `board` has length `size * size` with values: 0 = empty, 1 = Player 1 (top-to-bottom),
    2 = Player 2 (left-to-right). On a completely filled Hex board, exactly one player wins
    (Hex theorem: no draws!). Returns 1, 2, or 0 (unfinished).
    """
    # Check Player 1: connects row 0 to row size-1
    q: deque[int] = deque()
    seen = [False] * (size * size)
    for c in range(size):
        if board[c] == 1:
            q.append(c)
            seen[c] = True
    while q:
        idx = q.popleft()
        r, c = divmod(idx, size)
        if r == size - 1:
            return 1
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                nidx = nr * size + nc
                if not seen[nidx] and board[nidx] == 1:
                    seen[nidx] = True
                    q.append(nidx)

    # Check Player 2: connects col 0 to col size-1
    q.clear()
    seen = [False] * (size * size)
    for r in range(size):
        idx = r * size
        if board[idx] == 2:
            q.append(idx)
            seen[idx] = True
    while q:
        idx = q.popleft()
        r, c = divmod(idx, size)
        if c == size - 1:
            return 2
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                nidx = nr * size + nc
                if not seen[nidx] and board[nidx] == 2:
                    seen[nidx] = True
                    q.append(nidx)
    return 0


def solve_hex_position(
    board: List[int],
    to_move: int,
    size: int,
    memo: Optional[Dict[Tuple[Tuple[int, ...], int], int]] = None,
) -> int:
    """
    Exact negamax with memoization. Returns `+1` if `to_move` has a forced win, `-1` if forced loss.
    """
    if memo is None:
        memo = {}
    key = (tuple(board), to_move)
    if key in memo:
        return memo[key]

    w = check_hex_winner(board, size)
    if w != 0:
        res = 1 if w == to_move else -1
        memo[key] = res
        return res

    empties = [i for i, v in enumerate(board) if v == 0]
    opp = 3 - to_move
    best = -1
    for m in empties:
        board[m] = to_move
        val = -solve_hex_position(board, opp, size, memo)
        board[m] = 0
        if val == 1:
            best = 1
            break
    memo[key] = best
    return best


def canonicalize_to_p1(board: Sequence[int], to_move: int, size: int) -> Tuple[List[int], List[int]]:
    """
    If `to_move == 2`, transpose the Hex board `(r, c) -> (c, r)` and swap colors `1 <-> 2` so the
    active player ALWAYS connects top-to-bottom as token `1`! Also returns index mapping.
    """
    if to_move == 1:
        return list(board), list(range(size * size))
    swapped = [0] * (size * size)
    inv_map = [0] * (size * size)
    for r in range(size):
        for c in range(size):
            old_idx = r * size + c
            new_idx = c * size + r
            v = board[old_idx]
            swapped[new_idx] = 0 if v == 0 else (3 - v)
            inv_map[new_idx] = old_idx
    return swapped, inv_map


def analyze_tactical_board(
    board_p1: List[int],
    size: int,
    memo: Dict[Tuple[Tuple[int, ...], int], int],
) -> Optional[Dict]:
    """
    Given a canonical position (`to_move = 1`, unfinished), compute for every legal move `a`:
      - `minimax_val[a] in {-1, +1}` (worst-case outcome against optimal P2 reply)
      - `optimistic_win_rate[a] in [0, 1]` (fraction of P2 replies after `a` where P1 still has a win!)
      - `refutation_move[a]` (a winning reply for P2 if `minimax_val[a] == -1`, else -1)
    Keep only non-trivial decision states that have >=1 winning move AND >=1 losing move!
    """
    if check_hex_winner(board_p1, size) != 0:
        return None
    empties = [i for i, v in enumerate(board_p1) if v == 0]
    if len(empties) < 3:
        return None

    win_moves: List[int] = []
    lose_moves: List[int] = []
    opt_rates: Dict[int, float] = {}
    refutations: Dict[int, int] = {}

    for a in empties:
        board_p1[a] = 1
        if check_hex_winner(board_p1, size) == 1:
            win_moves.append(a)
            opt_rates[a] = 1.0
            refutations[a] = -1
            board_p1[a] = 0
            continue

        rem_opp = [j for j in empties if j != a]
        p1_survives = 0
        first_refut = -1
        for b in rem_opp:
            board_p1[b] = 2
            # Now P1 to move: does P1 win (+1) or lose (-1)?
            v = solve_hex_position(board_p1, 1, size, memo)
            board_p1[b] = 0
            if v == 1:
                p1_survives += 1
            elif first_refut == -1:
                first_refut = b

        board_p1[a] = 0
        rate = p1_survives / max(1, len(rem_opp))
        opt_rates[a] = round(rate, 4)
        if first_refut == -1:
            win_moves.append(a)
            refutations[a] = -1
        else:
            lose_moves.append(a)
            refutations[a] = first_refut

    if not win_moves or not lose_moves:
        return None

    # Sharp Refutation Trap: losing move `m` survives >= 75% of legal opponent replies (only 1 refutation
    # on 4-5 reply boards, or <=1-2 refutations on deeper 6-7 reply boards), maximally fooling optimistic rollouts!
    trap_moves = [m for m in lose_moves if len(empties) - 1 >= 4 and opt_rates[m] >= 0.75 - 1e-6]
    return {
        "board": list(board_p1),
        "num_empty": len(empties),
        "win_moves": win_moves,
        "lose_moves": lose_moves,
        "trap_moves": trap_moves,
        "is_trap": len(trap_moves) > 0,
        "optimistic_rates": {str(k): v for k, v in opt_rates.items()},
        "refutations": {str(k): v for k, v in refutations.items()},
    }


def build_hex_tactics_dataset(
    size: int = 4,
    num_train: int = 12000,
    num_test_id: int = 600,
    num_test_ood: int = 400,
    train_empty_range: Tuple[int, int] = (4, 6),
    ood_empty_range: Tuple[int, int] = (7, 8),
    seed: int = 42,
    cache_path: Optional[str] = None,
) -> Dict[str, List[Dict]]:
    """
    Build disjoint train / in-distribution test (`4..6` empty cells) / OOD deeper-ply test (`7..8`
    empty cells) tactical Hex datasets with exact minimax labels and opponent refutations.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    rng = random.Random(seed)
    memo: Dict[Tuple[Tuple[int, ...], int], int] = {}
    seen_boards = set()
    id_pool: List[Dict] = []
    ood_pool: List[Dict] = []
    n_cells = size * size

    def sample_position_with_empties(k_empty: int) -> Optional[Dict]:
        n_filled = n_cells - k_empty
        # Balanced stones: P1 has ceil(n_filled/2) or floor(n_filled/2) so P1 is to move
        # Standard turn order: P1 moves first -> if n_filled is even, P1=n_filled//2, P2=n_filled//2, to_move=1;
        # if n_filled is odd, P1=n_filled//2 + 1, P2=n_filled//2, to_move=2 (canonicalized to P1!).
        cells = list(range(n_cells))
        rng.shuffle(cells)
        board = [0] * n_cells
        if n_filled % 2 == 0:
            n1 = n_filled // 2
            for idx in cells[:n1]:
                board[idx] = 1
            for idx in cells[n1:n_filled]:
                board[idx] = 2
            to_move = 1
        else:
            n1 = n_filled // 2 + 1
            for idx in cells[:n1]:
                board[idx] = 1
            for idx in cells[n1:n_filled]:
                board[idx] = 2
            to_move = 2
        canon_board, _ = canonicalize_to_p1(board, to_move, size)
        b_key = tuple(canon_board)
        if b_key in seen_boards:
            return None
        info = analyze_tactical_board(canon_board, size, memo)
        if info is not None:
            seen_boards.add(b_key)
        return info

    needed_id = num_train + num_test_id
    attempts = 0
    while len(id_pool) < needed_id and attempts < needed_id * 35:
        attempts += 1
        k_e = rng.randint(train_empty_range[0], train_empty_range[1])
        rec = sample_position_with_empties(k_e)
        if rec is not None:
            id_pool.append(rec)

    attempts_ood = 0
    while len(ood_pool) < num_test_ood and attempts_ood < num_test_ood * 45:
        attempts_ood += 1
        k_e = rng.randint(ood_empty_range[0], ood_empty_range[1])
        rec = sample_position_with_empties(k_e)
        if rec is not None:
            ood_pool.append(rec)

    rng.shuffle(id_pool)
    splits = {
        "size": size,
        "train": id_pool[:num_train],
        "test_id": id_pool[num_train : num_train + num_test_id],
        "test_ood_deep": ood_pool,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(splits, f)
    return splits
