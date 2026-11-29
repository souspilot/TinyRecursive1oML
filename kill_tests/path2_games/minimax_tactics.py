#!/usr/bin/env python3
"""
Kill Test 2B: Perfect-Information 2-Player Minimax Tactical Hex & Depth Extrapolation.

Compares 4 neural architectures at matched parameter budget (~3.5M params) on Tactical Hex (`4x4`
or `5x5`), specifically stratifying accuracy on **Trap Positions** (where a tempting blunder wins
against >=65% of opponent replies so optimistic single-player energy/rollout models prefer it, yet
loses to 1 sharp opponent refutation) AND **OOD Deeper-Ply Tactics** (`7..8` empty cells):

  1. `feedforward`    : Unlooped 8-layer Transformer (Ruoss et al. feed-forward amortization baseline)
  2. `trm_looped`     : Deterministic 2-layer Looped Transformer (`T=10`, MinLoss over winning moves)
  3. `ebr_sxm`        : Energy-Based Reasoner (`z_{t+1} = z_t - alpha * grad_z E(z; x)`, Forward+Reverse
                        SXM over K=8 rollouts, picking lowest-energy move at test time)
  4. `saddle_minimax` : Coupled Player-Opponent Saddle-Point Looped Transformer (`T=10` extragradient-
                        like coupled protagonist `u_t` + adversary refutation `v_t` loops, explicitly
                        predicting opponent refutations and scoring `max_a min_b V(u, v)`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hex_tactics_data import build_hex_tactics_dataset


class GridBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, use_math_attn: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_math_attn = use_math_attn
        self.norm1 = nn.LayerNorm(d_model)
        if use_math_attn:
            # Explicit math attention supports second-order autograd (`create_graph=True`) needed by EBR
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out_proj = nn.Linear(d_model, d_model)
        else:
            self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 3 * d_model), nn.GELU(), nn.Linear(3 * d_model, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        if self.use_math_attn:
            b, n, c = h.shape
            q, k, v = self.qkv(h).view(b, n, 3, self.n_heads, self.head_dim).unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            probs = F.softmax(scores, dim=-1)
            a = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, n, c)
            a = self.out_proj(a)
        else:
            a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class FeedForwardHexNet(nn.Module):
    """Unlooped 8-layer Transformer (matched ~4.5M parameters to 2-layer looped models)."""

    def __init__(self, n_cells: int, d_model: int = 256, n_layers: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(3, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_cells, d_model) * 0.02)
        self.blocks = nn.ModuleList([GridBlock(d_model) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, board: torch.Tensor, legal_mask: torch.Tensor, loops: int = 0) -> torch.Tensor:
        h = self.emb(board) + self.pos
        for blk in self.blocks:
            h = blk(h)
        logits = self.head(self.norm(h)).squeeze(-1)
        return logits.masked_fill(~legal_mask, -1e9)


class TRMLoopedHexNet(nn.Module):
    """Weight-tied 2-layer Looped Transformer (`z_{t+1} = f_theta(z_t + e_x)`)."""

    def __init__(self, n_cells: int, d_model: int = 384) -> None:
        super().__init__()
        self.emb = nn.Embedding(3, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_cells, d_model) * 0.02)
        self.adapter = nn.Linear(2 * d_model, d_model)
        self.core = nn.ModuleList([GridBlock(d_model, n_heads=8, use_math_attn=True) for _ in range(2)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(
        self, board: torch.Tensor, legal_mask: torch.Tensor, loops: int = 10, grad_loops: int = 4
    ) -> torch.Tensor:
        e_x = self.emb(board) + self.pos
        z = torch.zeros_like(e_x)
        ng = max(0, loops - grad_loops)
        for t in range(loops):
            if t < ng:
                with torch.no_grad():
                    h = self.adapter(torch.cat([z, e_x], dim=-1))
                    for blk in self.core:
                        h = blk(h)
                    z = self.norm(h)
                z = z.detach()
            else:
                h = self.adapter(torch.cat([z, e_x], dim=-1))
                for blk in self.core:
                    h = blk(h)
                z = self.norm(h)
        return self.head(z).squeeze(-1).masked_fill(~legal_mask, -1e9)


class EBRHexNet(nn.Module):
    """
    Energy-Based Reasoner (`arXiv:2611.08977`) on Tactical Hex:
      z_{t+1} = z_t - alpha * grad_z E_theta(z_t; e_x)
    At test time, rolls out K=8 candidate trajectories from z_0 ~ N(0, I) and picks the move from
    the lowest-energy trajectory (`One Score, Three Decisions`).
    """

    def __init__(self, n_cells: int, d_model: int = 320) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(3, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_cells, d_model) * 0.02)
        self.adapter = nn.Linear(2 * d_model, d_model)
        self.core = nn.ModuleList([GridBlock(d_model, n_heads=8, use_math_attn=True) for _ in range(2)])
        self.e_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.move_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def energy(self, z: torch.Tensor, e_x: torch.Tensor) -> torch.Tensor:
        h = self.adapter(torch.cat([z, e_x], dim=-1))
        for blk in self.core:
            h = blk(h)
        # Pool across board cells + mild quadratic confinement
        return self.e_head(h).squeeze(-1).mean(dim=-1) + 0.02 * z.pow(2).mean(dim=(1, 2))

    def rollout(
        self,
        e_x: torch.Tensor,  # [B, N, D]
        legal_mask: torch.Tensor,  # [B, N]
        z0: torch.Tensor,  # [B, N, D]
        loops: int = 8,
        grad_loops: int = 3,
        alpha: float = 0.30,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = z0
        ng = max(0, loops - grad_loops)
        for t in range(loops):
            track = t >= ng
            with torch.enable_grad():
                z_in = z if track else z.detach()
                z_in.requires_grad_(True)
                ex_in = e_x if track else e_x.detach()
                e_sum = self.energy(z_in, ex_in).sum()
                (gz,) = torch.autograd.grad(e_sum, z_in, create_graph=track)
            z = (z_in - alpha * gz) if track else (z_in - alpha * gz).detach()
        e_fin = self.energy(z, e_x)
        logits = self.move_head(z).squeeze(-1).masked_fill(~legal_mask, -1e9)
        return logits, e_fin


class CoupledMinimaxHexNet(nn.Module):
    """
    Coupled Player-Opponent Saddle-Point Looped Transformer (`saddle_minimax`):
      Maintains BOTH a protagonist proposal state `u_t` [B, N, D] AND an adversarial refutation
      state `v_t` [B, N, D]. At each recurrent step (with extragradient lookahead):
        1. Adversary `v` updates to simulate the sharpest counter-threat against protagonist `u`.
        2. Protagonist `u` updates against that looked-ahead counter-threat `v_mid`!
      Outputs:
        - Protagonist move logits `pi_u(a)`
        - Per-move worst-case minimax survival score `q_minimax(a)` AND predicted opponent refutation
          logits `refut_v(b | a)` for each candidate move `a`!
    """

    def __init__(self, n_cells: int, d_model: int = 256) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(3, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_cells, d_model) * 0.02)

        # Shared protagonist & adversary recurrent blocks (coupled via `[u, v, e_x]`)
        self.u_adapter = nn.Linear(3 * d_model, d_model)
        self.v_adapter = nn.Linear(3 * d_model, d_model)
        self.u_core = GridBlock(d_model, n_heads=8)
        self.v_core = GridBlock(d_model, n_heads=8)
        self.u_norm = nn.LayerNorm(d_model)
        self.v_norm = nn.LayerNorm(d_model)

        self.move_head = nn.Linear(2 * d_model, 1)
        # Pairwise bilinear interaction `u_a^T W v_b` predicts whether opponent cell `b` refutes move `a`!
        self.refut_bilinear = nn.Linear(d_model, d_model, bias=False)

    def step_uv(self, u: torch.Tensor, v: torch.Tensor, e_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        du = self.u_core(self.u_adapter(torch.cat([u, v, e_x], dim=-1)))
        dv = self.v_core(self.v_adapter(torch.cat([v, u, e_x], dim=-1)))
        return self.u_norm(u + 0.5 * du), self.v_norm(v + 0.5 * dv)

    def forward(
        self,
        board: torch.Tensor,
        legal_mask: torch.Tensor,
        loops: int = 10,
        grad_loops: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e_x = self.emb(board) + self.pos
        u = torch.zeros_like(e_x)
        v = torch.zeros_like(e_x)
        ng = max(0, loops - grad_loops)

        for t in range(loops):
            if t < ng:
                with torch.no_grad():
                    # Extragradient-inspired coupled lookahead: mid-step then full-step
                    u_mid, v_mid = self.step_uv(u, v, e_x)
                    _, v_look = self.step_uv(u_mid, v_mid, e_x)
                    u, _ = self.step_uv(u, v_look, e_x)
                    v = v_look
                u, v = u.detach(), v.detach()
            else:
                u_mid, v_mid = self.step_uv(u, v, e_x)
                _, v_look = self.step_uv(u_mid, v_mid, e_x)
                u, _ = self.step_uv(u, v_look, e_x)
                v = v_look

        # Pairwise refutation threat matrix R[batch, a, b]: how strongly opponent reply `b` refutes `a`
        wu = self.refut_bilinear(u)  # [B, N, D]
        refut_logits = torch.bmm(wu, v.transpose(1, 2)) / math.sqrt(self.d_model)  # [B, N, N]
        # Mask illegal opponent replies `b` (either occupied or equal to `a`)
        n_cells = board.shape[1]
        eye = torch.eye(n_cells, dtype=torch.bool, device=board.device).unsqueeze(0)
        opp_legal = legal_mask.unsqueeze(1) & (~eye)  # [B, N, N]
        refut_masked = refut_logits.masked_fill(~opp_legal, -1e9)

        # Worst-case adversary threat against move `a`: max_b R[a, b] (smooth logsumexp)
        worst_threat = torch.logsumexp(refut_masked, dim=-1).clamp(-20.0, 20.0)
        base_score = self.move_head(torch.cat([u, v], dim=-1)).squeeze(-1)
        minimax_logits = (base_score - 0.5 * worst_threat).masked_fill(~legal_mask, -1e9)
        return minimax_logits, refut_masked


# ---------------------------------------------------------------------------
# Tensor Packing & Evaluation
# ---------------------------------------------------------------------------
def pack_hex_records(records: List[Dict], n_cells: int) -> Dict[str, torch.Tensor]:
    boards = []
    legal = []
    win_mask = []
    trap_flag = []
    refut_targets = []  # [B, N]: -100 if move `a` is winning/illegal, else refuting cell `b`

    for r in records:
        b = r["board"]
        boards.append(b)
        leg = [v == 0 for v in b]
        legal.append(leg)
        wm = [False] * n_cells
        for m in r["win_moves"]:
            wm[m] = True
        win_mask.append(wm)
        trap_flag.append(bool(r["is_trap"]))
        rt = [-100] * n_cells
        for k_str, ref_b in r["refutations"].items():
            if ref_b >= 0:
                rt[int(k_str)] = int(ref_b)
        refut_targets.append(rt)

    return {
        "board": torch.tensor(boards, dtype=torch.long),
        "legal": torch.tensor(legal, dtype=torch.bool),
        "win_mask": torch.tensor(win_mask, dtype=torch.bool),
        "is_trap": torch.tensor(trap_flag, dtype=torch.bool),
        "refut": torch.tensor(refut_targets, dtype=torch.long),
    }


@torch.no_grad()
def evaluate_hex_model(
    method: str,
    model: nn.Module,
    packed: Dict[str, torch.Tensor],
    device: torch.device,
    loops: int = 10,
) -> Dict[str, float]:
    model.eval()
    bsz_eval = 128
    n_total = packed["board"].shape[0]
    correct_all = 0
    trap_total = 0
    trap_correct = 0

    for s in range(0, n_total, bsz_eval):
        xb = packed["board"][s : s + bsz_eval].to(device)
        lb = packed["legal"][s : s + bsz_eval].to(device)
        wb = packed["win_mask"][s : s + bsz_eval].to(device)
        tb = packed["is_trap"][s : s + bsz_eval].to(device)

        if method == "feedforward":
            logits = model(xb, lb)
        elif method == "trm_looped":
            logits = model(xb, lb, loops=loops, grad_loops=0)
        elif method == "ebr_sxm":
            assert isinstance(model, EBRHexNet)
            k_roll = 8
            ex = model.emb(xb) + model.pos
            ex_r = ex.unsqueeze(0).expand(k_roll, -1, -1, -1).reshape(k_roll * xb.shape[0], xb.shape[1], -1)
            lb_r = lb.unsqueeze(0).expand(k_roll, -1, -1).reshape(k_roll * xb.shape[0], -1)
            z0 = 0.5 * torch.randn_like(ex_r)
            cand_logits, cand_e = model.rollout(ex_r, lb_r, z0, loops=loops, grad_loops=0)
            # Pick lowest-energy trajectory per board (`EBR` selection rule)
            best_k = cand_e.view(k_roll, xb.shape[0]).argmin(dim=0)
            cand_logits = cand_logits.view(k_roll, xb.shape[0], -1)
            logits = cand_logits.gather(0, best_k.view(1, xb.shape[0], 1).expand(1, xb.shape[0], xb.shape[1])).squeeze(0)
        elif method == "saddle_minimax":
            logits, _ = model(xb, lb, loops=loops, grad_loops=0)
        else:
            raise ValueError(method)

        pred = logits.argmax(dim=-1)
        is_win = wb.gather(1, pred.unsqueeze(1)).squeeze(1)
        correct_all += int(is_win.sum().item())
        trap_total += int(tb.sum().item())
        trap_correct += int((is_win & tb).sum().item())

    return {
        "win_acc": correct_all / max(1, n_total),
        "trap_acc": trap_correct / max(1, trap_total),
        "num_examples": n_total,
        "num_traps": trap_total,
    }


def minloss_over_winning_moves(logits: torch.Tensor, win_mask: torch.Tensor) -> torch.Tensor:
    """
    Multi-solution MinLoss over all valid winning moves `W(x)`:
      min_{a in W(x)} -log softmax(logits)_a  ==  -max_{a in W(x)} log_softmax(logits)_a
    """
    logp = F.log_softmax(logits, dim=-1)
    win_logp = logp.masked_fill(~win_mask, -1e9)
    return (-win_logp.max(dim=-1).values).mean()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kill Test 2B: Tactical Hex Minimax & Traps")
    parser.add_argument("--size", type=int, default=4)
    parser.add_argument("--num_train", type=int, default=12000)
    parser.add_argument("--num_test_id", type=int, default=600)
    parser.add_argument("--num_test_ood", type=int, default=400)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--data_cache", type=str, default="kill_tests/assets/hex4_tactics.json")
    parser.add_argument("--out_json", type=str, default="kill_tests/results/path2b_minimax_tactics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    print(f"[Path 2B] Building/loading {args.size}x{args.size} Tactical Hex dataset...")
    splits = build_hex_tactics_dataset(
        size=args.size,
        num_train=args.num_train,
        num_test_id=args.num_test_id,
        num_test_ood=args.num_test_ood,
        cache_path=args.data_cache,
    )
    n_cells = args.size * args.size
    train_pack = pack_hex_records(splits["train"], n_cells)
    test_id_pack = pack_hex_records(splits["test_id"], n_cells)
    test_ood_pack = pack_hex_records(splits["test_ood_deep"], n_cells)
    print(
        f"  Train={len(splits['train'])} (traps={int(train_pack['is_trap'].sum())}) | "
        f"Test-ID={len(splits['test_id'])} (traps={int(test_id_pack['is_trap'].sum())}) | "
        f"Test-OOD-Deep={len(splits['test_ood_deep'])} (traps={int(test_ood_pack['is_trap'].sum())})"
    )

    methods = ["feedforward", "trm_looped", "ebr_sxm", "saddle_minimax"]
    depth_sweep = [2, 4, 8, 10, 16, 20]
    summary_by_method: Dict[str, Dict] = {}

    for m_name in methods:
        seed_runs: List[Dict] = []
        for sd in args.seeds:
            torch.manual_seed(sd)
            random.seed(sd)
            if m_name == "feedforward":
                model: nn.Module = FeedForwardHexNet(n_cells).to(device)
            elif m_name == "trm_looped":
                model = TRMLoopedHexNet(n_cells).to(device)
            elif m_name == "ebr_sxm":
                model = EBRHexNet(n_cells).to(device)
            else:
                model = CoupledMinimaxHexNet(n_cells).to(device)

            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
            n_tr = train_pack["board"].shape[0]
            steps_m = args.steps

            for step in range(1, steps_m + 1):
                model.train()
                idx = torch.randint(0, n_tr, (args.batch_size,))
                xb = train_pack["board"][idx].to(device)
                lb = train_pack["legal"][idx].to(device)
                wb = train_pack["win_mask"][idx].to(device)
                rb = train_pack["refut"][idx].to(device)

                opt.zero_grad(set_to_none=True)
                if m_name == "feedforward":
                    logits = model(xb, lb)
                    loss = minloss_over_winning_moves(logits, wb)
                elif m_name == "trm_looped":
                    logits = model(xb, lb, loops=10, grad_loops=4)
                    loss = minloss_over_winning_moves(logits, wb)
                elif m_name == "ebr_sxm":
                    assert isinstance(model, EBRHexNet)
                    k_r = 4
                    ex = model.emb(xb) + model.pos
                    z0_all = 0.5 * torch.randn(k_r, xb.shape[0], n_cells, model.d_model, device=device)
                    with torch.no_grad():
                        ex_r = ex.detach().unsqueeze(0).expand(k_r, -1, -1, -1).reshape(k_r * xb.shape[0], n_cells, -1)
                        lb_r = lb.unsqueeze(0).expand(k_r, -1, -1).reshape(k_r * xb.shape[0], n_cells)
                        cand_lg, _ = model.rollout(ex_r, lb_r, z0_all.view(k_r * xb.shape[0], n_cells, -1), loops=8, grad_loops=0)
                        logp = F.log_softmax(cand_lg, dim=-1).view(k_r, xb.shape[0], n_cells)
                        win_lp = logp.masked_fill(~wb.unsqueeze(0), -1e9).max(dim=-1).values
                        best_k = (-win_lp).argmin(dim=0)
                    z0_win = z0_all.gather(
                        0, best_k.view(1, xb.shape[0], 1, 1).expand(1, xb.shape[0], n_cells, model.d_model)
                    ).squeeze(0)
                    win_lg, e_fin = model.rollout(ex, lb, z0_win, loops=8, grad_loops=3)
                    loss = minloss_over_winning_moves(win_lg, wb) + 0.05 * e_fin.mean()
                else:
                    assert isinstance(model, CoupledMinimaxHexNet)
                    logits, refut_lg = model(xb, lb, loops=10, grad_loops=4)
                    move_loss = minloss_over_winning_moves(logits, wb)
                    # Supervise adversary refutation head on losing candidate moves `rb != -100`
                    has_ref = rb != -100
                    if bool(has_ref.any()):
                        ref_loss = F.cross_entropy(refut_lg[has_ref], rb[has_ref])
                    else:
                        ref_loss = torch.tensor(0.0, device=device)
                    loss = move_loss + 0.4 * ref_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            id_m = evaluate_hex_model(m_name, model, test_id_pack, device=device, loops=10)
            ood_by_depth = {}
            for lp in ([10] if m_name == "feedforward" else depth_sweep):
                ood_by_depth[f"T={lp}"] = evaluate_hex_model(m_name, model, test_ood_pack, device=device, loops=lp)

            seed_runs.append({"params": n_params, "test_id": id_m, "test_ood_by_depth": ood_by_depth})
            print(
                f"  [{m_name:<15} | seed={sd} | {n_params/1e6:.2f}M] "
                f"ID WinAcc={100*id_m['win_acc']:.1f}% | ID TrapAcc={100*id_m['trap_acc']:.1f}% | "
                f"OOD(T=10)={100*ood_by_depth['T=10']['win_acc']:.1f}%"
                + (f" -> OOD(T=20)={100*ood_by_depth['T=20']['win_acc']:.1f}%" if "T=20" in ood_by_depth else "")
            )

        def avg(vals: List[float]) -> float:
            return sum(vals) / max(1, len(vals))

        ood_depths_avg = {}
        for k_d in seed_runs[0]["test_ood_by_depth"]:
            ood_depths_avg[k_d] = {
                "win_acc": avg([r["test_ood_by_depth"][k_d]["win_acc"] for r in seed_runs]),
                "trap_acc": avg([r["test_ood_by_depth"][k_d]["trap_acc"] for r in seed_runs]),
            }

        summary_by_method[m_name] = {
            "params": seed_runs[0]["params"],
            "id_win_acc": avg([r["test_id"]["win_acc"] for r in seed_runs]),
            "id_trap_acc": avg([r["test_id"]["trap_acc"] for r in seed_runs]),
            "ood_by_depth": ood_depths_avg,
        }

    print("\n" + "=" * 92)
    print("PATH 2B KILL TEST SUMMARY: Tactical Hex (Win Accuracy, Trap Avoidance & OOD Depth Scaling)")
    print("=" * 92)
    print(f"{'Method':<16} {'Params':>8} {'ID Win%':>10} {'ID Trap%':>10} {'OOD@T=10':>11} {'OOD@T=20':>11}")
    for m_name, s in summary_by_method.items():
        t10 = 100 * s["ood_by_depth"]["T=10"]["win_acc"]
        t20 = 100 * s["ood_by_depth"].get("T=20", s["ood_by_depth"]["T=10"])["win_acc"]
        print(
            f"{m_name:<16} {s['params']/1e6:>7.2f}M {100*s['id_win_acc']:>9.1f}% "
            f"{100*s['id_trap_acc']:>9.1f}% {t10:>10.1f}% {t20:>10.1f}%"
        )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"size": args.size, "elapsed_minutes": round((time.time() - t0) / 60.0, 2), "methods": summary_by_method},
            f,
            indent=2,
        )
    print(f"\n[Path 2B] Saved results to {args.out_json} ({(time.time() - t0)/60.0:.1f} min)")


if __name__ == "__main__":
    main()
