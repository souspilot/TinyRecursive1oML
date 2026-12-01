#!/usr/bin/env python3
"""
Mechanistic Interpretability Probes on Saved Chess Tactics Checkpoints (`*_best.pt`):

Runs three fast (~2-3 min on 1 A100) mechanistic probes on `OOD-Mate5+` puzzles:
  1. Implicit Turn-Clock Linear Probe (Zero-Shot on Unseen Loops `t = 6, 7, 8`):
     Fits a single linear classifier `w^T h_t + b` on seen loops `t = 1..5` to predict `t % 2`
     (MAX/White vs MIN/Black) on `looped_4l_pv_noturn` (which has ZERO turn embedding and ZERO
     loop-index encoding!), then evaluates zero-shot on unseen loops `t = 6, 7, 8` and compares
     against `looped_4l_width` (no PV loss).
  2. Causal Turn Steering (1D Activation Intervention):
     Shifts `z_t` along the 1D probe direction `u_turn = w / ||w||` at `t = 1` (White -> Black) and
     `t = 2` (Black -> White) and measures whether `ply_head(z_t)` switches the color of the piece
     it moves!
  3. Future Latent Board-State Probe (Othello-GPT style — Changed-Square Accuracy!):
     Fits a shared linear square probe `R^D -> 13 piece classes` on `Z_t[:, :64]` (`t = 1..5`) to
     decode the TRUE future board `board_t` after `m_1..m_t` are played, evaluating specifically on
     **Changed Squares** (`board_t[sq] != board_0[sq]`, where echoing `board_0` gets 0.0%!) across
     `t = 1..5` and zero-shot `t = 6, 7` — comparing `looped_4l_pv_noturn`, `unlooped_12l_pv`, and
     `looped_4l_width`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_deep_chess import find_legal_move_from_code, tokens_to_board
from train_chess_tactics import build_chess_model, load_npz_split


PIECE_TO_TOK_CANON = {
    "P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6,
    "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12,
}


def load_ckpt_model(ckpt_path: str, device: torch.device) -> Tuple[nn.Module, str, int]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = blob["arch"]
    sd = blob["state_dict"]
    d_model = int(sd["emb.weight"].shape[1])
    mlp_hidden = int(sd[next(k for k in sd if k.endswith(".mlp.w1.weight"))].shape[0])
    model = build_chess_model(arch, d_model=d_model, n_heads=8, mlp_hidden=mlp_hidden).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, arch, d_model


def build_future_boards(boards_np: np.ndarray, pv_np: np.ndarray, max_plies: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate `m_1..m_t` on each canonical board (keeping coordinates fixed in ply-0 White-up frame!).
    Returns:
      - `future_boards`: `[N, max_plies + 1, 64]` uint8 (`t=0` is initial board, `t=1..7` after `m_1..m_t`)
      - `valid_ply`    : `[N, max_plies + 1]` bool indicating PV reached ply `t` cleanly.
    """
    n = boards_np.shape[0]
    future = np.zeros((n, max_plies + 1, 64), dtype=np.uint8)
    valid = np.zeros((n, max_plies + 1), dtype=bool)
    future[:, 0, :] = boards_np[:, :64]
    valid[:, 0] = True

    for i in range(n):
        b = tokens_to_board(boards_np[i])
        for t in range(1, max_plies + 1):
            code = int(pv_np[i, t - 1])
            if code < 0:
                break
            mv = find_legal_move_from_code(b, code)
            if mv is None:
                break
            b.push(mv)
            arr = np.zeros(64, dtype=np.uint8)
            for sq, pc in b.piece_map().items():
                arr[sq] = PIECE_TO_TOK_CANON[pc.symbol()]
            future[i, t, :] = arr
            valid[i, t] = True
    return future, valid


@torch.no_grad()
def collect_latent_states(
    model: nn.Module,
    arch: str,
    boards_np: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_loops: int = 8,
    batch_size: int = 256,
) -> torch.Tensor:
    """
    Collect intermediate square token states `[N, T_states, 64, D]` on CPU (float32):
      - For looped models: loops `t = 1..max_loops` (`T_states = max_loops`).
      - For `unlooped_12l_pv`: tap layers `4, 6, 8, 10, 12` (`T_states = 5`).
    """
    n = boards_np.shape[0]
    use_amp = device.type == "cuda"
    chunks: List[torch.Tensor] = []

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = torch.from_numpy(boards_np[s:e].astype(np.int64)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if arch.startswith("looped_"):
                e_x = model.emb(xb) + model.pos
                z = model.z0.expand(xb.shape[0], -1, -1)
                seq_states = []
                for t in range(1, max_loops + 1):
                    z = model._step(z, e_x, ply_idx=t - 1)
                    seq_states.append(z[:, :64, :].float().cpu())
                chunks.append(torch.stack(seq_states, dim=1))  # [B, T, 64, D]
            elif arch.startswith("ebr_"):
                from train_chess_tactics import _ebr_sphere
                e_x = model.emb(xb) + model.pos
                gen = torch.Generator(device=e_x.device).manual_seed(0)
                z = _ebr_sphere(torch.randn(e_x.shape, device=e_x.device, dtype=e_x.dtype, generator=gen))
                seq_states = []
                for t in range(1, max_loops + 1):
                    z = model._step(z, e_x, graded=False)
                    seq_states.append(z[:, :64, :].float().cpu())
                chunks.append(torch.stack(seq_states, dim=1))  # [B, T, 64, D]
            else:
                h = model.emb(xb) + model.pos
                tap_set = {3, 5, 7, 9, 11}
                seq_states = []
                for idx, blk in enumerate(model.blocks):
                    h = blk(h)
                    if idx in tap_set:
                        seq_states.append(h[:, :64, :].float().cpu())
                chunks.append(torch.stack(seq_states, dim=1))  # [B, 5, 64, D]
    return torch.cat(chunks, dim=0)


def run_turn_clock_probe(
    states: torch.Tensor,  # [N, 8, 64, D]
    n_train: int,
    device: torch.device,
) -> Tuple[Dict[str, Dict[str, float]], torch.Tensor, torch.Tensor, nn.Linear]:
    """
    Fit linear classifier on pooled `h_t = states[:, t, :, :].mean(dim=1)` over `t = 0..4` (plies 1..5)
    to predict `y = t % 2` (`0` = White/MAX, `1` = Black/MIN). Evaluate on held-out puzzles across `t = 1..8`.
    """
    h = states.mean(dim=2)  # [N, 8, D]
    d = h.shape[-1]
    x_tr = h[:n_train, :5, :].reshape(-1, d).to(device)
    y_tr = torch.arange(5, device=device).remainder(2).repeat(n_train).float()

    # Exact closed-form ridge logistic/linear probe (fast & deterministic, 250 steps AdamW)
    probe = nn.Linear(d, 1).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(250):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(probe(x_tr).squeeze(-1), y_tr)
        loss.backward()
        opt.step()

    res: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for t in range(states.shape[1]):
            xt = h[n_train:, t, :].to(device)
            logits = probe(xt).squeeze(-1)
            pred = (logits > 0).long()
            target = t % 2
            acc = (pred == target).float().mean().item()
            res[f"t={t+1}"] = {"acc": acc, "mean_logit": logits.mean().item(), "expected_turn": "White" if target == 0 else "Black"}

        # Compute mean White vs Black state difference across seen plies for causal steering
        mu_white = h[:n_train, [0, 2, 4], :].mean(dim=(0, 1)).to(device)
        mu_black = h[:n_train, [1, 3], :].mean(dim=(0, 1)).to(device)
        w_dir = probe.weight.squeeze(0).detach()
    return res, w_dir, (mu_white - mu_black), probe


@torch.no_grad()
def run_causal_turn_steering(
    model: nn.Module,
    boards_np: np.ndarray,
    w_dir: torch.Tensor,
    delta_wb: torch.Tensor,
    turn_probe: nn.Linear,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_eval: int = 500,
) -> Dict[str, Dict[str, float]]:
    """
    PRE-`_step` Causal Intervention on `looped_4l_pv_noturn` (testing whether `f_theta` itself reads
    the latent turn state to decide which color moves next AND whether the oscillator phase-resets!):
      - Intervene on `z_1` (White state, whose normal next step `z_2 = _step(z_1)` plays BLACK):
        add `-alpha * vec` (pushing `z_1` toward Black) so `f_theta` thinks Black just moved and
        therefore generates a WHITE move at `z_2`, and then oscillates back to BLACK at `z_3`!
      - Intervene on `z_2` (Black state, whose normal next step `z_3 = _step(z_2)` plays WHITE):
        add `+alpha * vec` (pushing `z_2` toward White) so `f_theta` generates a BLACK move at `z_3`,
        and oscillates back to WHITE at `z_4`!
    Tests BOTH the 1D probe direction `u = w / ||w||` AND the full mean-difference `delta_wb`.
    """
    if not hasattr(model, "ply_head"):
        return {}
    u = F.normalize(w_dir.float(), dim=0)  # [D]
    # Align `u` so `+u` points toward WHITE (same orientation as `delta_wb = mu_white - mu_black`)
    if torch.dot(u, delta_wb.float()).item() < 0:
        u = -u
    proj_mag = torch.dot(delta_wb.float(), u).abs().item()
    vec_1d = proj_mag * u  # 1D projection of White - Black
    vec_full = delta_wb.float()  # Full D-dim White - Black mean difference

    n_act = min(n_eval, boards_np.shape[0])
    xb = torch.from_numpy(boards_np[:n_act].astype(np.int64)).to(device)
    b0 = boards_np[:n_act, :64]  # 1..6 = White, 7..12 = Black
    use_amp = device.type == "cuda"

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        e_x = model.emb(xb) + model.pos
        z0 = model.z0.expand(xb.shape[0], -1, -1)
        z1 = model._step(z0, e_x, ply_idx=0)
        z2 = model._step(z1, e_x, ply_idx=1)

    out: Dict[str, Dict[str, float]] = {}
    configs = [
        ("pre_step_1D_z1_to_z2(B->W)", z1, -1.0, vec_1d, (0.0, 1.0, 2.0, 4.0, 8.0)),
        ("pre_step_1D_z2_to_z3(W->B)", z2, +1.0, vec_1d, (0.0, 1.0, 2.0, 4.0, 8.0)),
        ("pre_step_FULL_z1_to_z2(B->W)", z1, -1.0, vec_full, (0.0, 0.5, 1.0, 1.5)),
        ("pre_step_FULL_z2_to_z3(W->B)", z2, +1.0, vec_full, (0.0, 0.5, 1.0, 1.5)),
    ]
    for label, z_base, sign_dir, vec, alphas in configs:
        row: Dict[str, float] = {}
        for alpha in alphas:
            shift = (sign_dir * alpha * vec).to(z_base.dtype).view(1, 1, -1)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                z_next = model._step(z_base + shift, e_x, ply_idx=1)
                z_next2 = model._step(z_next, e_x, ply_idx=2)
                lg = model.ply_head(z_next).float()
            from_sq = (lg.argmax(dim=-1) // 64).cpu().numpy()
            picked_tok = b0[np.arange(n_act), from_sq]
            white_frac = float(((picked_tok >= 1) & (picked_tok <= 6)).mean())
            black_frac = float(((picked_tok >= 7) & (picked_tok <= 12)).mean())
            # Also check turn-clock probe on `z_next` and `z_next2` (logit < 0 => White, > 0 => Black)
            clk1_w = float((turn_probe(z_next[:, :64, :].float().mean(dim=1)).squeeze(-1) < 0).float().mean().item())
            clk2_w = float((turn_probe(z_next2[:, :64, :].float().mean(dim=1)).squeeze(-1) < 0).float().mean().item())
            row[f"a={alpha:g}"] = {
                "W%": round(100.0 * white_frac, 1),
                "B%": round(100.0 * black_frac, 1),
                "clk1_W%": round(100.0 * clk1_w, 1),
                "clk2_W%": round(100.0 * clk2_w, 1),
            }
        out[label] = row
    return out


def run_future_board_probe(
    states: torch.Tensor,  # [N, T, 64, D]
    future_boards: np.ndarray,  # [N, 8, 64]
    valid_ply: np.ndarray,  # [N, 8]
    n_train: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """
    Othello-GPT style linear square probe `R^D -> 13 piece classes` trained on `t = 1..5` (probe-train
    puzzles), evaluated on held-out puzzles across `t = 1..5` and zero-shot `t = 6, 7`.
    Reports BOTH All-Square Accuracy AND Changed-Square Accuracy (`board_t[sq] != board_0[sq]`,
    where echoing `board_0` scores 0.0%!).
    """
    n, t_avail, _, d = states.shape
    t_train = min(5, t_avail)
    probe = nn.Linear(d, 13).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)

    # Assemble probe-train square features on valid plies `t = 1..t_train`
    fb_t = torch.from_numpy(future_boards.astype(np.int64))
    vp_t = torch.from_numpy(valid_ply)

    xs, ys = [], []
    for t in range(1, t_train + 1):
        mask = vp_t[:n_train, t]
        if bool(mask.any()):
            xs.append(states[:n_train, t - 1][mask].reshape(-1, d))
            ys.append(fb_t[:n_train, t][mask].reshape(-1))
    x_tr = torch.cat(xs, dim=0)
    y_tr = torch.cat(ys, dim=0)

    # Mini-batch train linear probe (fast, ~3s on GPU)
    bsz = 16384
    n_sq = x_tr.shape[0]
    for _ in range(12):
        perm = torch.randperm(n_sq)
        for s in range(0, n_sq, bsz):
            idx = perm[s : s + bsz]
            opt.zero_grad()
            loss = F.cross_entropy(probe(x_tr[idx].to(device)), y_tr[idx].to(device))
            loss.backward()
            opt.step()

    res: Dict[str, Dict[str, float]] = {}
    t_eval_max = min(7, t_avail)
    with torch.no_grad():
        for t in range(1, t_eval_max + 1):
            mask = vp_t[n_train:, t]
            if not bool(mask.any()):
                continue
            z_ev = states[n_train:, t - 1][mask].to(device)  # [M, 64, D]
            y_ev = fb_t[n_train:, t][mask].to(device)  # [M, 64]
            b0_ev = fb_t[n_train:, 0][mask].to(device)  # [M, 64]
            pred = probe(z_ev).argmax(dim=-1)
            all_acc = (pred == y_ev).float().mean().item()
            changed = y_ev != b0_ev
            chg_acc = (pred[changed] == y_ev[changed]).float().mean().item() if bool(changed.any()) else 0.0
            res[f"t={t}"] = {"all_sq_acc": all_acc, "changed_sq_acc": chg_acc}
    return res


def run_per_ply_board_probe(
    states: torch.Tensor,  # [N, T, 64, D]
    future_boards: np.ndarray,  # [N, 8, 64]
    valid_ply: np.ndarray,  # [N, 8]
    n_train: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """
    Fair control for `unlooped_12l_pv` vs `looped_4l_pv_noturn`:
    Fits a SEPARATE linear probe `R^D -> 13` for each ply `t = 1..5` individually so untied layers
    are not handicapped by basis drift across depth. Comparing Shared vs Per-Ply quantifies both:
      (a) raw future-board decodability at each ply, and
      (b) coordinate-basis alignment across plies (Shared ≈ Per-Ply iff basis is shared!).
    """
    _, t_avail, _, d = states.shape
    t_max = min(5, t_avail)
    fb_t = torch.from_numpy(future_boards.astype(np.int64))
    vp_t = torch.from_numpy(valid_ply)

    res: Dict[str, Dict[str, float]] = {}
    bsz = 16384
    for t in range(1, t_max + 1):
        tr_mask = vp_t[:n_train, t]
        ev_mask = vp_t[n_train:, t]
        if not bool(tr_mask.any()) or not bool(ev_mask.any()):
            continue
        x_tr = states[:n_train, t - 1][tr_mask].reshape(-1, d)
        y_tr = fb_t[:n_train, t][tr_mask].reshape(-1)

        probe = nn.Linear(d, 13).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)
        n_sq = x_tr.shape[0]
        for _ in range(15):
            perm = torch.randperm(n_sq)
            for s in range(0, n_sq, bsz):
                idx = perm[s : s + bsz]
                opt.zero_grad()
                loss = F.cross_entropy(probe(x_tr[idx].to(device)), y_tr[idx].to(device))
                loss.backward()
                opt.step()

        with torch.no_grad():
            z_ev = states[n_train:, t - 1][ev_mask].to(device)
            y_ev = fb_t[n_train:, t][ev_mask].to(device)
            b0_ev = fb_t[n_train:, 0][ev_mask].to(device)
            pred = probe(z_ev).argmax(dim=-1)
            all_acc = (pred == y_ev).float().mean().item()
            changed = y_ev != b0_ev
            chg_acc = (pred[changed] == y_ev[changed]).float().mean().item() if bool(changed.any()) else 0.0
            res[f"t={t}"] = {"all_sq_acc": all_acc, "changed_sq_acc": chg_acc}
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanistic Probes for Looped Chess Transformers")
    parser.add_argument("--data_dir", type=str, default="experiments/chess_tactics/data")
    parser.add_argument("--num_puzzles", type=int, default=2000)
    parser.add_argument("--out_json", type=str, default="experiments/chess_tactics/results/mechanistic_probes.json")
    parser.add_argument(
        "--ckpts",
        type=str,
        nargs="+",
        default=[
            "experiments/chess_tactics/results/chess_looped_4l_pv_noturn_seed43_best.pt",
            "experiments/chess_tactics/results_matched_params/chess_looped_4l_pv_noturn_seed42_best.pt",
            "experiments/chess_tactics/results/chess_looped_4l_width_seed43_best.pt",
            "experiments/chess_tactics/results/chess_unlooped_12l_pv_seed42_best.pt",
        ],
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    t0 = time.time()

    b_t, pv_t = load_npz_split(os.path.join(args.data_dir, "test_ood_mate5.npz"))
    n = min(args.num_puzzles, b_t.shape[0])
    n_train = int(0.75 * n)
    boards_np = b_t[:n].numpy()
    pv_np = pv_t[:n].numpy()
    future_boards, valid_ply = build_future_boards(boards_np, pv_np, max_plies=7)

    results: Dict[str, Dict] = {}
    for ckpt_fp in args.ckpts:
        if not os.path.exists(ckpt_fp):
            print(f"Skipping missing checkpoint: {ckpt_fp}")
            continue
        tag = os.path.basename(ckpt_fp).replace("_best.pt", "")
        model, arch, d_model = load_ckpt_model(ckpt_fp, device)
        tag_full = f"{tag}_d{d_model}"
        print(f"\n=== Probing {tag_full} ===")

        states = collect_latent_states(model, arch, boards_np, device, amp_dtype, max_loops=8)
        rec: Dict = {"arch": arch, "d_model": d_model}

        if arch.startswith(("looped_", "ebr_")):
            turn_res, w_dir, delta_wb, turn_probe = run_turn_clock_probe(states, n_train=n_train, device=device)
            rec["turn_clock_probe"] = turn_res
            t_str = "  ".join(f"{k}:{100*v['acc']:.1f}%({v['mean_logit']:+.1f})" for k, v in turn_res.items())
            print(f"  [1. Turn Clock Probe (t=6..8 ZERO-SHOT)] {t_str}")

            if arch.startswith("looped_"):
                steer_res = run_causal_turn_steering(
                    model, boards_np[n_train:], w_dir, delta_wb, turn_probe, device, amp_dtype, n_eval=min(500, n - n_train)
                )
                rec["causal_turn_steering"] = steer_res
                for sname, svals in steer_res.items():
                    s_str = "  ".join(
                        f"{k}:W={v['W%']}%/B={v['B%']}%(clk1W={v['clk1_W%']}%,clk2W={v['clk2_W%']}%)"
                        for k, v in svals.items()
                    )
                    print(f"  [2. Pre-Step Steering: {sname}] {s_str}")

        board_res = run_future_board_probe(states, future_boards, valid_ply, n_train=n_train, device=device)
        rec["future_board_probe"] = board_res
        b_str = "  ".join(f"{k}:{100*v['changed_sq_acc']:.1f}%chg({100*v['all_sq_acc']:.1f}%all)" for k, v in board_res.items())
        print(f"  [3a. Future Board Probe — SHARED (Changed-Sq!)]  {b_str}")

        per_ply_res = run_per_ply_board_probe(states, future_boards, valid_ply, n_train=n_train, device=device)
        rec["future_board_probe_per_ply"] = per_ply_res
        p_str = "  ".join(f"{k}:{100*v['changed_sq_acc']:.1f}%chg({100*v['all_sq_acc']:.1f}%all)" for k, v in per_ply_res.items())
        print(f"  [3b. Future Board Probe — PER-PLY (Control)]     {p_str}")
        results[tag_full] = rec

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"elapsed_min": round((time.time() - t0) / 60.0, 2), "probes": results}, f, indent=2)
    print(f"\nSaved {args.out_json} in {(time.time()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
