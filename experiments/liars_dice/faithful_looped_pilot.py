#!/usr/bin/env python3
"""
Faithful Pilot: Unlooped 6-Layer Transformer vs. Faithful 2-Layer Looped Transformer on Liar's Dice (1d6).

Clean 2-paradigm comparison (zero custom MLP shortcuts, zero confounders):
  1. `unlooped_6l`      : Standard 6-layer Pre-Norm Transformer (`d=192, h=6`, ~2.1M params)
  2. `looped_2l_width`  : Faithful 2-layer Looped Transformer at MATCHED WIDTH (`d=192, h=6`, ~0.75M params = 3x fewer)
  3. `looped_2l_params` : Faithful 2-layer Looped Transformer at MATCHED PARAMS (`d=320, h=8`, ~2.1M params)

Faithful Looped Transformer design (Saunshi et al. 2025; Geiping et al. 2025; Labovich 2026):
  - Loops a full 2-layer Pre-Norm Transformer block directly over the `[B, 13, D]` token sequence.
  - Persistent input recall/re-injection at every loop (`adapter([Z_t, E_x])`) + outer LayerNorm.
  - Variable loop count during training (`T in {3, 4, 6, 8, 10, 12}`), deep supervision at `T//2` and `T`,
    and full gradients through the final `grad_loops=4` iterations.
  - Identical counterfactual MMD self-play outer trainer (`eta=0.25, tau=0.08->0.005`) with fail-fast
    CFR+ oracle and tabular MMD preflight assertions.
  - Tracks both BEST and FINAL checkpoints and runs `T = 1, 2, 3, 4, 6, 8, 12, 16, 24, 32` test-time
    loop scaling on both.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from liars_dice_env import (
    NUM_ACTIONS,
    NUM_FACES,
    NUM_INFOSETS,
    NUM_MASKS,
    VectorizedLiarsDice,
)


class PreNormTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        mlp_dim = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class UnloopedTransformer(nn.Module):
    """Standard 6-layer Pre-Norm bidirectional Transformer over the 13 infoset tokens."""

    def __init__(
        self,
        vocab_size: int = 16,
        seq_len: int = 13,
        n_actions: int = 13,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 6,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([PreNormTransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_actions)

    def forward_with_aux(
        self,
        tokens: torch.Tensor,
        legal_mask: torch.Tensor,
        loops: int = 8,
        grad_loops: int = 4,
        return_mid: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
        h = self.emb(tokens) + self.pos[:, : tokens.shape[1], :]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        pooled = 0.5 * h[:, 0, :] + 0.5 * h[:, 1:, :].mean(dim=1)
        logits = self.head(pooled).masked_fill(~legal_mask, -1e9)
        return logits, None, 0.0


class FaithfulLoopedTransformer(nn.Module):
    """
    Faithful 2-layer Looped Transformer over `[B, 13, D]` tokens:
      - Input embedding `E_x = tok_emb(x) + pos_emb`
      - Shared 2-layer Pre-Norm Transformer core applied `T` times with input re-injection
        `H = adapter([Z_t, E_x])`, `Z_{t+1} = outer_norm(Core(H))`
      - Readout from pooled final token states `[B, 13, D] -> [B, 13 actions]`
    """

    def __init__(
        self,
        vocab_size: int = 16,
        seq_len: int = 13,
        n_actions: int = 13,
        d_model: int = 192,
        n_heads: int = 6,
        core_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.z0 = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.adapter = nn.Linear(2 * d_model, d_model)
        self.core = nn.ModuleList([PreNormTransformerBlock(d_model, n_heads) for _ in range(core_layers)])
        self.outer_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_actions)

    def _readout(self, z: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        pooled = 0.5 * z[:, 0, :] + 0.5 * z[:, 1:, :].mean(dim=1)
        return self.head(pooled).masked_fill(~legal_mask, -1e9)

    def _step(self, z: torch.Tensor, e_x: torch.Tensor) -> torch.Tensor:
        h = self.adapter(torch.cat([z, e_x], dim=-1))
        for blk in self.core:
            h = blk(h)
        return self.outer_norm(h)

    def forward_with_aux(
        self,
        tokens: torch.Tensor,
        legal_mask: torch.Tensor,
        loops: int = 8,
        grad_loops: int = 4,
        return_mid: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
        e_x = self.emb(tokens) + self.pos[:, : tokens.shape[1], :]
        z = self.z0[:, : tokens.shape[1], :].expand(tokens.shape[0], -1, -1)
        no_grad_steps = max(0, loops - grad_loops) if torch.is_grad_enabled() else loops
        mid_step = max(no_grad_steps + 1, loops - max(1, grad_loops // 2)) if loops > 1 else 1
        mid_logits: Optional[torch.Tensor] = None
        osc = 0.0

        for t in range(1, loops + 1):
            z_prev = z
            if t <= no_grad_steps:
                with torch.no_grad():
                    z = self._step(z, e_x)
                z = z.detach()
            else:
                z = self._step(z, e_x)
            if return_mid and t == mid_step and t > no_grad_steps:
                mid_logits = self._readout(z, legal_mask)
            if t == loops:
                osc = (z - z_prev).norm(dim=-1).mean().item()

        logits = self._readout(z, legal_mask)
        return logits, mid_logits, osc


def build_pilot_model(arch: str) -> nn.Module:
    if arch == "unlooped_6l":
        return UnloopedTransformer(d_model=192, n_heads=6, n_layers=6)
    if arch == "looped_2l_width":
        return FaithfulLoopedTransformer(d_model=192, n_heads=6, core_layers=2)
    if arch == "looped_2l_params":
        # d=320, 2-layer looped Transformer matches ~2.1M parameters of unlooped_6l
        return FaithfulLoopedTransformer(d_model=320, n_heads=8, core_layers=2)
    raise ValueError(f"Unknown arch: {arch}")


def make_stratified_split(
    env: VectorizedLiarsDice, holdout_frac: float, seed: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    if holdout_frac <= 0.0:
        all_true = torch.ones(NUM_INFOSETS, dtype=torch.bool, device=env.device)
        return all_true, torch.zeros(NUM_INFOSETS, dtype=torch.bool, device=env.device)
    rng = random.Random(seed)
    train_masks = [True] * NUM_MASKS
    masks_by_depth: List[List[int]] = env.tables["masks_by_depth"]  # type: ignore[assignment]
    for d in range(1, 12):
        ms = list(masks_by_depth[d])
        rng.shuffle(ms)
        n_hold = int(round(len(ms) * holdout_frac))
        for m in ms[:n_hold]:
            train_masks[m] = False
    t1d = torch.tensor(train_masks, dtype=torch.bool, device=env.device)
    train_info = t1d.unsqueeze(1).expand(NUM_MASKS, NUM_FACES).reshape(NUM_INFOSETS)
    return train_info, ~train_info


@torch.no_grad()
def evaluate_policy(
    model: nn.Module, env: VectorizedLiarsDice, loops: int = 8, eval_bsz: int = 4096
) -> Tuple[torch.Tensor, float]:
    model.eval()
    probs = torch.zeros(NUM_INFOSETS, NUM_ACTIONS, device=env.device)
    oscs: List[float] = []
    for s in range(0, NUM_INFOSETS, eval_bsz):
        e = min(NUM_INFOSETS, s + eval_bsz)
        lg, _, osc = model.forward_with_aux(env.tokens[s:e], env.legal_mask[s:e], loops=loops, grad_loops=0)
        probs[s:e] = F.softmax(lg.float(), dim=-1)
        oscs.append(osc)
    return probs.view(NUM_MASKS, NUM_FACES, NUM_ACTIONS), sum(oscs) / max(1, len(oscs))


def kl_to_oracle(policy_3d: torch.Tensor, oracle_3d: torch.Tensor, mask: torch.Tensor) -> float:
    if not bool(mask.any()):
        return 0.0
    p = oracle_3d.view(NUM_INFOSETS, NUM_ACTIONS)[mask].clamp_min(1e-9)
    q = policy_3d.view(NUM_INFOSETS, NUM_ACTIONS)[mask].clamp_min(1e-9)
    return (p * (p.log() - q.log())).sum(dim=-1).mean().item()


def summarize_pilot(results_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(results_dir, "pilot_*.json")))
    if not files:
        print(f"No pilot_*.json files found in {results_dir}")
        return

    grouped: Dict[Tuple[str, str], List[Dict]] = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        reg = f"holdout={d['holdout_frac']:.2f}"
        grouped.setdefault((reg, d["arch"]), []).append(d)

    for reg in sorted({k[0] for k in grouped}):
        print("\n" + "=" * 108)
        print(f"FAITHFUL PILOT SUMMARY ({reg} | Liar's Dice 1d6, 24,576 infosets)")
        print("=" * 108)
        print(
            f"{'Arch':<18} {'Params':>7} {'Seeds':>5} {'Best Exp (↓)':>16} {'Final Exp (↓)':>16} "
            f"{'T=3 (Matched)':>14} {'T=8':>9} {'T=16':>9} {'T=32':>9}"
        )
        print("-" * 108)
        for arch in ["unlooped_6l", "looped_2l_width", "looped_2l_params"]:
            runs = grouped.get((reg, arch), [])
            if not runs:
                continue

            def ms(vals: List[float]) -> Tuple[float, float]:
                mu = sum(vals) / len(vals)
                sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / max(1, len(vals)))
                return mu, sd

            b_mu, b_sd = ms([r["best_exploitability"] for r in runs])
            f_mu, f_sd = ms([r["final_exploitability"] for r in runs])
            p_m = runs[0]["params"] / 1e6

            def best_t(tv: int) -> str:
                k = f"T={tv}"
                if k not in runs[0]["best_ckpt_scaling"]:
                    return f"{b_mu:>9.4f}"
                mu, _ = ms([r["best_ckpt_scaling"][k]["exploitability"] for r in runs])
                return f"{mu:>9.4f}"

            print(
                f"{arch:<18} {p_m:>6.2f}M {len(runs):>5d} {b_mu:>9.4f}±{b_sd:<6.4f} {f_mu:>9.4f}±{f_sd:<6.4f} "
                f"{best_t(3):>14} {best_t(8)} {best_t(16)} {best_t(32)}"
            )
        print("=" * 108)


def main() -> None:
    parser = argparse.ArgumentParser(description="Faithful Unlooped vs Looped Transformer Pilot on Liar's Dice 1d6")
    parser.add_argument(
        "--arch",
        type=str,
        default="looped_2l_width",
        choices=["unlooped_6l", "looped_2l_width", "looped_2l_params"],
    )
    parser.add_argument("--summarize_dir", type=str, default=None)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--refresh_every", type=int, default=12)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--holdout_frac", type=float, default=0.20)
    parser.add_argument("--mmd_eta", type=float, default=0.25)
    parser.add_argument("--mmd_tau", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out_dir", type=str, default="experiments/liars_dice/pilot_results")
    args = parser.parse_args()

    if args.summarize_dir:
        summarize_pilot(args.summarize_dir)
        return

    if args.smoke:
        args.steps = min(args.steps, 100)
        args.batch_size = min(args.batch_size, 256)
        args.eval_every = min(args.eval_every, 50)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    t0 = time.time()

    env = VectorizedLiarsDice(device=device)
    oracle_pi, oracle_exp = env.solve_exact_mmd_oracle(iterations=300)
    assert oracle_exp < 0.05, f"Preflight FAILED: CFR+ oracle exp={oracle_exp:.4f}"
    tab_mmd_exp = env.verify_mmd_hyperparams_tabular(eta=args.mmd_eta, tau_start=args.mmd_tau)
    assert tab_mmd_exp < 0.20, f"Preflight FAILED: tabular MMD exp={tab_mmd_exp:.4f}"

    train_mask, holdout_mask = make_stratified_split(env, holdout_frac=args.holdout_frac, seed=0)
    train_indices = torch.where(train_mask)[0]

    model = build_pilot_model(args.arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    is_looped = args.arch != "unlooped_6l"

    print(
        f"[Faithful Pilot] arch={args.arch} | params={n_params/1e6:.2f}M | holdout={args.holdout_frac:.2f} "
        f"| seed={args.seed} | dev={device} | oracle_exp={oracle_exp:.5f} | tab_mmd={tab_mmd_exp:.4f}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    target_pi_flat = torch.zeros(NUM_INFOSETS, NUM_ACTIONS, device=device)
    sample_weights = torch.ones(train_indices.numel(), device=device)

    curve: List[Dict[str, float]] = []
    best_exp = 1e9
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())

    for step in range(1, args.steps + 1):
        if step < int(0.05 * args.steps):
            lr_now = args.lr * (step / max(1, int(0.05 * args.steps)))
        else:
            prog = (step - 0.05 * args.steps) / max(1.0, 0.95 * args.steps)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        if step == 1 or (step - 1) % args.refresh_every == 0:
            pi_cur, _ = evaluate_policy(model, env, loops=8)
            q_cf, _, r_opp = env.compute_counterfactual_values(pi_cur)
            tau_t = max(0.005, args.mmd_tau * (1.0 - 0.94 * (step / args.steps)))
            alpha = 1.0 / (1.0 + args.mmd_eta * tau_t)
            log_pi = pi_cur.clamp_min(1e-9).log()
            mmd_logits = (alpha * log_pi + (args.mmd_eta * alpha) * q_cf).masked_fill(~env.legal_mask_3d, -1e9)
            target_pi_flat = F.softmax(mmd_logits, dim=-1).view(NUM_INFOSETS, NUM_ACTIONS)
            r_train = r_opp.view(NUM_INFOSETS)[train_indices]
            sample_weights = r_train.sqrt() + 0.02

        model.train()
        draw = torch.multinomial(sample_weights, num_samples=args.batch_size, replacement=True)
        b_idx = train_indices[draw]
        xb = env.tokens[b_idx]
        mb = env.legal_mask[b_idx]
        yb = target_pi_flat[b_idx]

        train_loops = random.choice((3, 4, 6, 8, 10, 12)) if is_looped else 8
        optimizer.zero_grad(set_to_none=True)
        logits, mid_logits, _ = model.forward_with_aux(
            xb, mb, loops=train_loops, grad_loops=4, return_mid=is_looped
        )
        loss = -(yb * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        if mid_logits is not None:
            loss = loss + 0.30 * (-(yb * F.log_softmax(mid_logits, dim=-1)).sum(dim=-1).mean())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            pi_ev, osc = evaluate_policy(model, env, loops=8)
            exp_val, _ = env.compute_exact_exploitability(pi_ev)
            tr_kl = kl_to_oracle(pi_ev, oracle_pi, train_mask)
            ho_kl = kl_to_oracle(pi_ev, oracle_pi, holdout_mask)
            if exp_val < best_exp:
                best_exp = exp_val
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
            mins = (time.time() - t0) / 60.0
            curve.append(
                {
                    "step": step,
                    "exploitability": exp_val,
                    "train_kl": tr_kl,
                    "holdout_kl": ho_kl,
                    "step_osc": osc,
                    "elapsed_min": round(mins, 2),
                }
            )
            print(
                f"  step {step:5d}/{args.steps} | Exploit={exp_val:.4f} (best={best_exp:.4f}@{best_step}) "
                f"| TrainKL={tr_kl:.4f} | HoldoutKL={ho_kl:.4f} | Osc={osc:.3f} | {mins:.1f}m"
            )

    def run_scaling(state_dict: Dict) -> Dict[str, Dict[str, float]]:
        model.load_state_dict(state_dict)
        sweep = [8] if not is_looped else [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
        res: Dict[str, Dict[str, float]] = {}
        for t_ev in sweep:
            pi_t, osc_t = evaluate_policy(model, env, loops=t_ev)
            exp_t, _ = env.compute_exact_exploitability(pi_t)
            hkl_t = kl_to_oracle(pi_t, oracle_pi, holdout_mask)
            res[f"T={t_ev}"] = {"exploitability": exp_t, "holdout_kl": hkl_t, "step_osc": osc_t}
        return res

    final_scaling = run_scaling(copy.deepcopy(model.state_dict()))
    best_scaling = run_scaling(best_state)

    print(f"\n[Best-Ckpt (@step {best_step}) Test-Time Scaling | {args.arch}]")
    for k_t, v_t in best_scaling.items():
        print(f"  {k_t:<4} | Exploit={v_t['exploitability']:.4f} | HoldoutKL={v_t['holdout_kl']:.4f} | Osc={v_t['step_osc']:.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    reg_tag = f"ho{int(round(args.holdout_frac * 100))}"
    out_path = os.path.join(args.out_dir, f"pilot_{args.arch}_{reg_tag}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch": args.arch,
                "params": n_params,
                "holdout_frac": args.holdout_frac,
                "seed": args.seed,
                "steps": args.steps,
                "oracle_exploitability": oracle_exp,
                "best_step": best_step,
                "best_exploitability": best_exp,
                "final_exploitability": curve[-1]["exploitability"],
                "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
                "curve": curve,
                "best_ckpt_scaling": best_scaling,
                "final_ckpt_scaling": final_scaling,
            },
            f,
            indent=2,
        )
    print(f"[Faithful Pilot] Saved {out_path}")


if __name__ == "__main__":
    main()
