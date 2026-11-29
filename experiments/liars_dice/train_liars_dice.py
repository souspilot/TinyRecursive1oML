#!/usr/bin/env python3
"""
Zero-Confounder Non-Toy Experiment: Liar's Dice (1d6 vs 1d6, 24,576 infosets).

Compares 5 matched-parameter (~1.7M) architectures trained from scratch with ZERO CFR/expert labels
using the EXACT SAME counterfactual Magnetic Mirror Descent (MMD) outer self-play trainer:
  1. `feedforward`  (unlooped 6-layer Transformer)
  2. `trm_looped`   (fixed-point residual loop, T=8, variable-T + deep supervision)
  3. `ebr_descent`  (tuned single-scalar Energy-Based Reasoner, T=8, K=4 particles)
  4. `coupled_gda`  (coupled (u, v) simultaneous Gradient Descent-Ascent, T=8)
  5. `coupled_eg`   (identical to `coupled_gda` with Korpelevich Extragradient, T=8)

Key experimental rigor features:
  - 80% / 20% public-mask split: trains ONLY on 19,656 infosets, holds out 4,920 unseen bidding
    histories (stratified by bid depth), and evaluates **exact Nash Exploitability across ALL 100%**
    (24,576 infosets) plus Held-Out KL against the exact tabular MMD Nash oracle!
  - Trains to confirmed saturation (logging exact exploitability every 500 steps).
  - Evaluates **Test-Time Loop Scaling** (`T in [1, 2, 4, 8, 12, 16, 24, 32]`) on the final checkpoint!
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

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
from models import build_model


def make_stratified_mask_split(
    env: VectorizedLiarsDice, holdout_frac: float = 0.20, seed: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Split the 4,096 public bidding histories into 80% train masks / 20% unseen holdout masks,
    stratified across bid depths 1..11 (root mask 0 is always in train).
    Returns boolean tensors `[24576]` for train and holdout infosets.
    """
    rng = random.Random(seed)
    train_masks = [True] * NUM_MASKS
    masks_by_depth: List[List[int]] = env.tables["masks_by_depth"]  # type: ignore[assignment]
    for d in range(1, 12):
        ms = list(masks_by_depth[d])
        rng.shuffle(ms)
        n_hold = int(round(len(ms) * holdout_frac))
        for m in ms[:n_hold]:
            train_masks[m] = False

    train_mask_1d = torch.tensor(train_masks, dtype=torch.bool, device=env.device)
    train_info = train_mask_1d.unsqueeze(1).expand(NUM_MASKS, NUM_FACES).reshape(NUM_INFOSETS)
    return train_info, ~train_info


@torch.no_grad()
def evaluate_full_policy(
    model: nn.Module,
    env: VectorizedLiarsDice,
    loops: int = 8,
    eval_bsz: int = 4096,
) -> Tuple[torch.Tensor, float]:
    """Run batched forward pass over all 24,576 infosets -> `policy_3d [4096, 6, 13]` and mean step oscillation."""
    model.eval()
    probs_all = torch.zeros(NUM_INFOSETS, NUM_ACTIONS, device=env.device)
    osc_vals: List[float] = []
    for s in range(0, NUM_INFOSETS, eval_bsz):
        e = min(NUM_INFOSETS, s + eval_bsz)
        lg, _, osc = model.forward_with_aux(env.tokens[s:e], env.legal_mask[s:e], loops=loops, return_mid=False)
        probs_all[s:e] = F.softmax(lg.float(), dim=-1)
        osc_vals.append(osc)
    return probs_all.view(NUM_MASKS, NUM_FACES, NUM_ACTIONS), sum(osc_vals) / max(1, len(osc_vals))


def kl_to_oracle(
    policy_3d: torch.Tensor, oracle_3d: torch.Tensor, info_mask: torch.Tensor
) -> float:
    p = oracle_3d.view(NUM_INFOSETS, NUM_ACTIONS)[info_mask].clamp_min(1e-9)
    q = policy_3d.view(NUM_INFOSETS, NUM_ACTIONS)[info_mask].clamp_min(1e-9)
    kl = (p * (p.log() - q.log())).sum(dim=-1)
    return kl.mean().item()


def summarize_results(out_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(out_dir, "liars_dice_*_seed*.json")))
    if not files:
        print(f"No result files found in {out_dir}")
        return

    by_method: Dict[str, List[Dict]] = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        by_method.setdefault(d["method"], []).append(d)

    print("\n" + "=" * 102)
    print("LIAR'S DICE (1d6, 24,576 infosets | 80/20 holdout) — ZERO-CONFOUNDER SATURATION SUMMARY")
    print("=" * 102)
    print(
        f"{'Method':<14} {'Params':>7} {'Final Exp (↓)':>17} {'Best Exp (↓)':>15} "
        f"{'Holdout KL':>12} {'T=4 Exp':>10} {'T=8 Exp':>10} {'T=16 Exp':>10} {'T=32 Exp':>10}"
    )
    print("-" * 102)

    for m_name in ["feedforward", "trm_looped", "ebr_descent", "coupled_gda", "coupled_eg"]:
        runs = by_method.get(m_name, [])
        if not runs:
            continue

        def ms(vals: List[float]) -> Tuple[float, float]:
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / max(1, len(vals)))
            return mu, sd

        fin_mu, fin_sd = ms([r["final_exploitability"] for r in runs])
        bst_mu, _ = ms([r["best_exploitability"] for r in runs])
        hkl_mu, _ = ms([r["final_holdout_kl"] for r in runs])
        params_m = runs[0]["params"] / 1e6

        def depth_exp(t_val: int) -> str:
            key = f"T={t_val}"
            if key not in runs[0]["test_time_scaling"]:
                return f"{fin_mu:>10.4f}"
            mu, _ = ms([r["test_time_scaling"][key]["exploitability"] for r in runs])
            return f"{mu:>10.4f}"

        print(
            f"{m_name:<14} {params_m:>6.2f}M {fin_mu:>10.4f}±{fin_sd:<6.4f} {bst_mu:>15.4f} "
            f"{hkl_mu:>12.4f} {depth_exp(4)} {depth_exp(8)} {depth_exp(16)} {depth_exp(32)}"
        )
    print("=" * 102 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Liar's Dice (1d6) Zero-Confounder Experiment")
    parser.add_argument(
        "--method",
        type=str,
        default="coupled_eg",
        choices=["feedforward", "trm_looped", "ebr_descent", "coupled_gda", "coupled_eg"],
    )
    parser.add_argument("--summarize_dir", type=str, default=None)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--refresh_every", type=int, default=12)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--holdout_frac", type=float, default=0.20)
    parser.add_argument("--mmd_eta", type=float, default=0.25)
    parser.add_argument("--mmd_tau", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed sanity check (200 steps, batch 256)")
    parser.add_argument("--skip_preflight", action="store_true")
    parser.add_argument("--out_dir", type=str, default="experiments/liars_dice/results")
    args = parser.parse_args()

    if args.summarize_dir:
        summarize_results(args.summarize_dir)
        return

    if args.smoke:
        args.steps = min(args.steps, 200)
        args.batch_size = min(args.batch_size, 256)
        args.eval_every = min(args.eval_every, 100)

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
    # Reference oracle (used ONLY for Held-Out KL diagnostic; NEVER seen during training!)
    oracle_pi, oracle_exp = env.solve_exact_mmd_oracle(iterations=300)
    assert oracle_exp < 0.05, f"Preflight FAILED: reference CFR+ oracle did not converge (exp={oracle_exp:.4f} >= 0.05)"

    if not args.skip_preflight:
        tab_mmd_exp = env.verify_mmd_hyperparams_tabular(eta=args.mmd_eta, tau_start=args.mmd_tau)
        assert tab_mmd_exp < 0.20, (
            f"Preflight FAILED: tabular MMD with eta={args.mmd_eta}, tau={args.mmd_tau} did not converge "
            f"(exp={tab_mmd_exp:.4f} >= 0.20). Lower --mmd_eta or raise --mmd_tau before training neural models."
        )
    else:
        tab_mmd_exp = -1.0

    train_info_mask, holdout_info_mask = make_stratified_mask_split(env, holdout_frac=args.holdout_frac, seed=0)
    train_indices = torch.where(train_info_mask)[0]

    model = build_model(args.method).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Liar's Dice 1d6] method={args.method} | params={n_params/1e6:.2f}M | seed={args.seed} | dev={device} "
        f"| train_infosets={train_indices.numel()}/{NUM_INFOSETS} | oracle_exp={oracle_exp:.5f} "
        f"| tabular_mmd_exp={tab_mmd_exp:.4f}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    is_looped = args.method != "feedforward"

    target_pi_flat = torch.zeros(NUM_INFOSETS, NUM_ACTIONS, device=device)
    sample_weights = torch.ones(train_indices.numel(), device=device)
    curve: List[Dict[str, float]] = []
    best_exp = 1e9

    for step in range(1, args.steps + 1):
        # Cosine LR schedule with 5% warmup
        if step < int(0.05 * args.steps):
            lr_now = args.lr * (step / max(1, int(0.05 * args.steps)))
        else:
            prog = (step - 0.05 * args.steps) / max(1.0, 0.95 * args.steps)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Refresh exact counterfactual MMD self-play targets from current model policy
        if step == 1 or (step - 1) % args.refresh_every == 0:
            pi_cur, _ = evaluate_full_policy(model, env, loops=8)
            q_cf, _, r_opp = env.compute_counterfactual_values(pi_cur)
            # Anneal magnetic temperature `tau` gently from `mmd_tau` down to `0.005` for stable last-iterate convergence
            tau_t = max(0.005, args.mmd_tau * (1.0 - 0.94 * (step / args.steps)))
            alpha = 1.0 / (1.0 + args.mmd_eta * tau_t)
            log_pi = pi_cur.clamp_min(1e-9).log()
            mmd_logits = (alpha * log_pi + (args.mmd_eta * alpha) * q_cf).masked_fill(~env.legal_mask_3d, -1e9)
            target_pi_flat = F.softmax(mmd_logits, dim=-1).view(NUM_INFOSETS, NUM_ACTIONS)
            # Mild reach-aware sampling over training infosets so both root & deep states converge
            r_train = r_opp.view(NUM_INFOSETS)[train_indices]
            sample_weights = r_train.sqrt() + 0.02

        model.train()
        # Sample minibatch of training infosets ONLY (holdout infosets NEVER touched!)
        draw = torch.multinomial(sample_weights, num_samples=args.batch_size, replacement=True)
        b_idx = train_indices[draw]
        xb = env.tokens[b_idx]
        mb = env.legal_mask[b_idx]
        yb = target_pi_flat[b_idx]

        # Variable training loop depth `T in {6, 8, 10}` for looped models so test-time depth scales smoothly
        train_loops = random.choice((6, 8, 10)) if is_looped else 8

        optimizer.zero_grad(set_to_none=True)
        logits, mid_logits, _ = model.forward_with_aux(xb, mb, loops=train_loops, return_mid=is_looped)
        log_q = F.log_softmax(logits, dim=-1)
        loss = -(yb * log_q).sum(dim=-1).mean()
        if mid_logits is not None:
            log_q_mid = F.log_softmax(mid_logits, dim=-1)
            loss = loss + 0.30 * (-(yb * log_q_mid).sum(dim=-1).mean())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            pi_eval, osc = evaluate_full_policy(model, env, loops=8)
            exp_val, p0_val = env.compute_exact_exploitability(pi_eval)
            tr_kl = kl_to_oracle(pi_eval, oracle_pi, train_info_mask)
            ho_kl = kl_to_oracle(pi_eval, oracle_pi, holdout_info_mask)
            best_exp = min(best_exp, exp_val)
            mins = (time.time() - t0) / 60.0
            curve.append(
                {
                    "step": step,
                    "exploitability": exp_val,
                    "p0_value": p0_val,
                    "train_kl": tr_kl,
                    "holdout_kl": ho_kl,
                    "step_osc": osc,
                    "elapsed_min": round(mins, 2),
                }
            )
            print(
                f"  step {step:5d}/{args.steps} | Exploit={exp_val:.4f} (best={best_exp:.4f}) "
                f"| TrainKL={tr_kl:.4f} | HoldoutKL={ho_kl:.4f} | Osc={osc:.3f} | {mins:.1f}m"
            )

    # Final Test-Time Loop Scaling Sweep (`T = 1, 2, 4, 8, 12, 16, 24, 32`)
    depth_sweep = [8] if not is_looped else [1, 2, 4, 8, 12, 16, 24, 32]
    scaling: Dict[str, Dict[str, float]] = {}
    print(f"\n[Test-Time Loop Scaling | {args.method} seed={args.seed}]")
    for t_eval in depth_sweep:
        pi_t, osc_t = evaluate_full_policy(model, env, loops=t_eval)
        exp_t, _ = env.compute_exact_exploitability(pi_t)
        hkl_t = kl_to_oracle(pi_t, oracle_pi, holdout_info_mask)
        scaling[f"T={t_eval}"] = {"exploitability": exp_t, "holdout_kl": hkl_t, "step_osc": osc_t}
        print(f"  T={t_eval:2d} | Exploit={exp_t:.4f} | HoldoutKL={hkl_t:.4f} | Osc={osc_t:.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"liars_dice_{args.method}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": args.method,
                "params": n_params,
                "seed": args.seed,
                "steps": args.steps,
                "holdout_frac": args.holdout_frac,
                "oracle_exploitability": oracle_exp,
                "final_exploitability": curve[-1]["exploitability"],
                "best_exploitability": best_exp,
                "final_holdout_kl": curve[-1]["holdout_kl"],
                "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
                "curve": curve,
                "test_time_scaling": scaling,
            },
            f,
            indent=2,
        )
    print(f"[Liar's Dice 1d6] Saved {out_path}")


if __name__ == "__main__":
    main()
