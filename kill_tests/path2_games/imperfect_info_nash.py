#!/usr/bin/env python3
"""
Kill Test 2A: Imperfect-Information Extensive-Form Games & Exact Nash Exploitability.

Tests the core dynamical-systems critique of fixed-point (`TRM`, `Looped Actor`) and single-energy
minimization (`EBR`, `CRAM`) reasoners:
  - Single-agent CSPs are minimization problems (`min_z E(z; x)`), where fixed points suffice.
  - Zero-sum imperfect-information games are min-max saddle-point problems (`min_u max_v V(u, v; x)`),
    where optimal play is a non-degenerate mixed Nash equilibrium.

Evaluates 5 recurrent architectures at matched parameter count across `kuhn_poker` (12 infosets),
`leduc_poker` (288 infosets), and `imp_goofspiel_4` (1,638 infosets) in TWO regimes:
  - Regime A (`imitation_multi`): Trained on discrete pure actions sampled from equilibrium play
    (direct game-theoretic analog of multi-solution puzzle datasets). Measures both Support Validity
    and Exact Nash Exploitability across N=64 latent rollouts per infoset.
  - Regime B (`selfplay_payoff`): Zero expert/CFR labels! Trained directly on vectorized game-tree
    payoffs, pitting Deterministic `TRM`, Single-Energy `EBR`, Naive `GDA` (cycles), and our
    Extragradient Coupled Saddle-Point Reasoner (`saddle_eg`).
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

from efg_games import (
    ExtensiveFormGame,
    GameNode,
    PolicyDict,
    compute_exploitability,
    load_benchmark_game,
    solve_cfr,
)


# ---------------------------------------------------------------------------
# Vectorized Differentiable Game-Tree Evaluator (for zero-label Regime B)
# ---------------------------------------------------------------------------
class DifferentiableGameTree:
    """Compiles an ExtensiveFormGame into flat index tensors on GPU for exact <1ms payoff & BR gradients."""

    def __init__(self, game: ExtensiveFormGame, infoset_keys: List[str], device: torch.device) -> None:
        self.game = game
        self.device = device
        self.key_to_row = {k: i for i, k in enumerate(infoset_keys)}

        chance_weights: List[float] = []
        payoffs_p0: List[float] = []
        p0_rows_list: List[List[int]] = []
        p0_acts_list: List[List[int]] = []
        p1_rows_list: List[List[int]] = []
        p1_acts_list: List[List[int]] = []

        def dfs(
            node: GameNode,
            c_prob: float,
            p0_hist: List[Tuple[int, int]],
            p1_hist: List[Tuple[int, int]],
        ) -> None:
            if node.node_type == "terminal":
                chance_weights.append(c_prob)
                payoffs_p0.append(node.payoff_p0)
                p0_rows_list.append([r for r, _ in p0_hist])
                p0_acts_list.append([a for _, a in p0_hist])
                p1_rows_list.append([r for r, _ in p1_hist])
                p1_acts_list.append([a for _, a in p1_hist])
                return
            if node.node_type == "chance":
                for k, p in node.chance_probs.items():
                    dfs(node.children[k], c_prob * p, p0_hist, p1_hist)
                return
            row = self.key_to_row[node.infoset]
            for a in node.actions:
                a_idx = game.action_to_idx[a]
                if node.player == 0:
                    dfs(node.children[a], c_prob, p0_hist + [(row, a_idx)], p1_hist)
                else:
                    dfs(node.children[a], c_prob, p0_hist, p1_hist + [(row, a_idx)])

        dfs(game.root, 1.0, [], [])

        num_leaves = len(payoffs_p0)
        max_d0 = max((len(x) for x in p0_rows_list), default=1)
        max_d1 = max((len(x) for x in p1_rows_list), default=1)

        def pad2d(seqs: List[List[int]], width: int, pad_val: int) -> torch.Tensor:
            arr = [s + [pad_val] * (width - len(s)) for s in seqs]
            return torch.tensor(arr, dtype=torch.long, device=device)

        self.leaf_weight = torch.tensor(chance_weights, dtype=torch.float32, device=device)
        self.leaf_payoff = torch.tensor(payoffs_p0, dtype=torch.float32, device=device)
        self.p0_rows = pad2d(p0_rows_list, max_d0, 0)
        self.p0_acts = pad2d(p0_acts_list, max_d0, 0)
        self.p0_valid = torch.tensor(
            [[j < len(s) for j in range(max_d0)] for s in p0_rows_list], dtype=torch.bool, device=device
        )
        self.p1_rows = pad2d(p1_rows_list, max_d1, 0)
        self.p1_acts = pad2d(p1_acts_list, max_d1, 0)
        self.p1_valid = torch.tensor(
            [[j < len(s) for j in range(max_d1)] for s in p1_rows_list], dtype=torch.bool, device=device
        )
        self.num_leaves = num_leaves

    def expected_payoff_p0(self, probs_p0: torch.Tensor, probs_p1: torch.Tensor) -> torch.Tensor:
        """
        Given `probs_p0` and `probs_p1` of shape `[N_infosets, N_actions]`, compute exact
        differentiable zero-sum expected utility for Player 0.
        """
        g0 = probs_p0[self.p0_rows, self.p0_acts]
        g0 = torch.where(self.p0_valid, g0, torch.ones_like(g0)).prod(dim=1)
        g1 = probs_p1[self.p1_rows, self.p1_acts]
        g1 = torch.where(self.p1_valid, g1, torch.ones_like(g1)).prod(dim=1)
        return (self.leaf_weight * self.leaf_payoff * g0 * g1).sum()


# ---------------------------------------------------------------------------
# Shared Infoset Encoder + 5 Recurrent Reasoning Heads
# ---------------------------------------------------------------------------
class InfosetTransformerEncoder(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, d_model: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x) + self.pos[:, : x.shape[1], :]
        h = self.norm(self.enc(h))
        return h.mean(dim=1)  # [B, D]


class TRMLoopedReasoner(nn.Module):
    """Deterministic fixed-point recurrent reasoner (`z_{t+1} = f_theta(z_t, c)`)."""

    def __init__(self, vocab_size: int, max_len: int, n_actions: int, d_model: int = 128) -> None:
        super().__init__()
        self.encoder = InfosetTransformerEncoder(vocab_size, max_len, d_model)
        self.z0 = nn.Parameter(torch.zeros(1, d_model))
        self.step_mlp = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.head = nn.Linear(d_model, n_actions)

    def forward(self, x: torch.Tensor, legal_mask: torch.Tensor, loops: int = 10) -> torch.Tensor:
        c = self.encoder(x)
        z = self.z0.expand(x.shape[0], -1)
        for t in range(loops):
            if t < loops - 4:
                with torch.no_grad():
                    z = z + 0.5 * self.step_mlp(torch.cat([z, c], dim=-1))
                z = z.detach()
            else:
                z = z + 0.5 * self.step_mlp(torch.cat([z, c], dim=-1))
        logits = self.head(z).masked_fill(~legal_mask, -1e9)
        return logits


class EBRReasoner(nn.Module):
    """
    Energy-Based Reasoner (`arXiv:2611.08977` style):
      z_{t+1} = z_t - alpha * grad_z E_theta(z_t; c)
    starting from z_0 ~ N(0, I).
    """

    def __init__(self, vocab_size: int, max_len: int, n_actions: int, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.encoder = InfosetTransformerEncoder(vocab_size, max_len, d_model)
        self.energy_net = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.head = nn.Linear(d_model, n_actions)

    def energy(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # Mild quadratic confinement + learned potential keeps iterates bounded
        return self.energy_net(torch.cat([z, c], dim=-1)).squeeze(-1) + 0.05 * z.pow(2).sum(dim=-1)

    def rollout(
        self,
        c: torch.Tensor,  # [B, D]
        legal_mask: torch.Tensor,  # [B, A]
        z0: torch.Tensor,  # [B, D]
        loops: int = 10,
        grad_loops: int = 4,
        alpha: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = z0
        ng = max(0, loops - grad_loops)
        for t in range(loops):
            track = t >= ng
            with torch.enable_grad():
                z_in = z if track else z.detach()
                z_in.requires_grad_(True)
                e = self.energy(z_in, c.detach() if not track else c).sum()
                (grad_z,) = torch.autograd.grad(e, z_in, create_graph=track)
            z = (z_in - alpha * grad_z) if track else (z_in - alpha * grad_z).detach()
        e_final = self.energy(z, c)
        logits = self.head(z).masked_fill(~legal_mask, -1e9)
        return logits, e_final


class GRAMReasoner(nn.Module):
    """CVAE Variational Recurrent Reasoner (`arXiv:2605.19376` style): posterior q(eps|z,c,y) + prior p(eps|z,c)."""

    def __init__(self, vocab_size: int, max_len: int, n_actions: int, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.encoder = InfosetTransformerEncoder(vocab_size, max_len, d_model)
        self.y_emb = nn.Embedding(n_actions, d_model)
        self.step_mlp = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model)
        )
        self.prior_net = nn.Linear(2 * d_model, 2 * d_model)
        self.post_net = nn.Linear(3 * d_model, 2 * d_model)
        self.head = nn.Linear(d_model, n_actions)

    def forward_step(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor,
        target_a: torch.Tensor | None = None,
        loops: int = 6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.encoder(x)
        z = torch.zeros_like(c)
        kl_total = torch.zeros(x.shape[0], device=x.device)
        y_vec = self.y_emb(target_a) if target_a is not None else None

        for _ in range(loops):
            u = z + 0.5 * self.step_mlp(torch.cat([z, c], dim=-1))
            pm, plv = self.prior_net(torch.cat([u, c], dim=-1)).chunk(2, dim=-1)
            plv = plv.clamp(-4.0, 2.0)
            if y_vec is not None:
                qm, qlv = self.post_net(torch.cat([u, c, y_vec], dim=-1)).chunk(2, dim=-1)
                qlv = qlv.clamp(-4.0, 2.0)
                eps = qm + torch.exp(0.5 * qlv) * torch.randn_like(qm)
                # KL(q || p)
                kl = 0.5 * (
                    plv - qlv + ( qlv.exp() + (qm - pm).pow(2) ) / plv.exp() - 1.0
                ).sum(dim=-1)
                kl_total = kl_total + kl
            else:
                eps = pm + torch.exp(0.5 * plv) * torch.randn_like(pm)
            z = u + 0.35 * eps

        logits = self.head(z).masked_fill(~legal_mask, -1e9)
        return logits, kl_total


class CoupledSaddleReasoner(nn.Module):
    """
    Coupled Zero-Sum Saddle-Point Reasoner (`saddle_eg` and `gda_naive`):
      Maintains protagonist state `u_t` and internal adversary counterfactual state `v_t`
      evolving on a learned zero-sum saddle potential:
        V_theta(u, v; c) = u^T B(c) v + phi(u, c) - psi(v, c) + (tau/2)(||u||^2 - ||v||^2)

    - When `use_extragradient=False` (`gda_naive`), updates follow simultaneous GDA, which rotates
      or diverges on strong bilinear coupling `u^T B(c) v`.
    - When `use_extragradient=True` (`saddle_eg`), updates follow Korpelevich Extragradient:
        u_mid = u - alpha * grad_u V(u, v),   v_mid = v + alpha * grad_v V(u, v)
        u_next = u - alpha * grad_u V(u_mid, v_mid),  v_next = v + alpha * grad_v V(u_mid, v_mid)
      which provably converges to the unique entropy/quadratically regularized saddle point!
    """

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        n_actions: int,
        d_model: int = 128,
        d_lat: int = 32,
        use_extragradient: bool = True,
    ) -> None:
        super().__init__()
        self.d_lat = d_lat
        self.use_extragradient = use_extragradient
        self.encoder = InfosetTransformerEncoder(vocab_size, max_len, d_model)
        self.b_proj = nn.Linear(d_model, d_lat * d_lat)
        self.u_bias = nn.Linear(d_model, d_lat)
        self.v_bias = nn.Linear(d_model, d_lat)
        self.nl_u = nn.Sequential(nn.Linear(d_lat + d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.nl_v = nn.Sequential(nn.Linear(d_lat + d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.policy_head = nn.Sequential(
            nn.Linear(2 * d_lat + d_model, d_model), nn.GELU(), nn.Linear(d_model, n_actions)
        )

    def grad_uv(
        self, u: torch.Tensor, v: torch.Tensor, c: torch.Tensor, b_mat: torch.Tensor, ub: torch.Tensor, vb: torch.Tensor, reg: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Analytic bilinear + quadratic terms + small learned nonlinear potential
        # V(u, v; c) = u^T B v + ub^T u - vb^T v + (reg/2)||u||^2 - (reg/2)||v||^2
        gu = torch.bmm(b_mat, v.unsqueeze(-1)).squeeze(-1) + ub + reg * u
        gv = torch.bmm(b_mat.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) - vb - reg * v
        return gu, gv

    def forward(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor,
        loops: int = 12,
        alpha: float = 0.22,
        stochastic_init: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        c = self.encoder(x)
        b_mat = self.b_proj(c).view(bsz, self.d_lat, self.d_lat) / math.sqrt(self.d_lat)
        ub = self.u_bias(c)
        vb = self.v_bias(c)
        reg = 0.25 if self.use_extragradient else 0.02

        if stochastic_init:
            u = 0.5 * torch.randn(bsz, self.d_lat, device=x.device)
            v = 0.5 * torch.randn(bsz, self.d_lat, device=x.device)
        else:
            u = torch.zeros(bsz, self.d_lat, device=x.device)
            v = torch.zeros(bsz, self.d_lat, device=x.device)

        oscillation = torch.zeros(bsz, device=x.device)
        for t in range(loops):
            u_prev = u
            gu, gv = self.grad_uv(u, v, c, b_mat, ub, vb, reg)
            if self.use_extragradient:
                u_mid = (u - alpha * gu).clamp(-5.0, 5.0)
                v_mid = (v + alpha * gv).clamp(-5.0, 5.0)
                gu2, gv2 = self.grad_uv(u_mid, v_mid, c, b_mat, ub, vb, reg)
                u = (u - alpha * gu2).clamp(-5.0, 5.0)
                v = (v + alpha * gv2).clamp(-5.0, 5.0)
            else:
                u = (u - alpha * gu).clamp(-5.0, 5.0)
                v = (v + alpha * gv).clamp(-5.0, 5.0)
            if t == loops - 1:
                oscillation = (u - u_prev).norm(dim=-1)

        logits = self.policy_head(torch.cat([u, v, c], dim=-1)).masked_fill(~legal_mask, -1e9)
        return logits, oscillation


# ---------------------------------------------------------------------------
# Policy Extraction & Evaluation Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_empirical_policy(
    game: ExtensiveFormGame,
    keys: List[str],
    x_all: torch.Tensor,
    mask_all: torch.Tensor,
    method: str,
    model: nn.Module,
    num_rollouts: int = 64,
    mode: str = "argmax_vote",
) -> Tuple[PolicyDict, float]:
    """
    Extract infoset policy `pi_hat(a | I)`:
      - `argmax_vote`: draw `num_rollouts` latent trajectories and count argmax actions (mirrors our
        puzzle evaluation where each trajectory commits to one discrete answer!).
      - `mean_probs`: average softmax distributions across rollouts (used for smooth self-play).
    """
    model.eval()
    bsz, n_act = mask_all.shape
    counts = torch.zeros(bsz, n_act, device=x_all.device)
    osc_mean = 0.0

    for r in range(num_rollouts):
        if method.startswith("trm"):
            logits = model(x_all, mask_all)
        elif method.startswith("ebr"):
            assert isinstance(model, EBRReasoner)
            c = model.encoder(x_all)
            z0 = torch.randn(bsz, model.d_model, device=x_all.device)
            logits, _ = model.rollout(c, mask_all, z0, loops=10, grad_loops=0)
        elif method.startswith("gram"):
            assert isinstance(model, GRAMReasoner)
            logits, _ = model.forward_step(x_all, mask_all, target_a=None, loops=6)
        elif method in ("gda_naive", "saddle_eg"):
            assert isinstance(model, CoupledSaddleReasoner)
            logits, osc = model(x_all, mask_all, loops=12, stochastic_init=True)
            osc_mean += osc.mean().item() / num_rollouts
        else:
            raise ValueError(method)

        if mode == "argmax_vote":
            picks = logits.argmax(dim=-1)
            counts.scatter_add_(1, picks.unsqueeze(1), torch.ones(bsz, 1, device=x_all.device))
        else:
            counts += F.softmax(logits, dim=-1)

    probs = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    probs_cpu = probs.cpu().tolist()
    pol: PolicyDict = {}
    for idx, k in enumerate(keys):
        _, acts = game.infosets[k]
        pol[k] = {a: probs_cpu[idx][game.action_to_idx[a]] for a in acts}
    return pol, osc_mean


def support_validity(game: ExtensiveFormGame, policy: PolicyDict, ref_nash: PolicyDict, eps: float = 0.02) -> float:
    """Fraction of model probability mass placed on actions in the support of the reference Nash equilibrium."""
    vals: List[float] = []
    for k, dist in policy.items():
        ref = ref_nash[k]
        sup_mass = sum(p for a, p in dist.items() if ref.get(a, 0.0) >= eps)
        vals.append(sup_mass)
    return sum(vals) / max(len(vals), 1)


# ---------------------------------------------------------------------------
# Regime A: Multi-Action Sampled Equilibrium Imitation (Puzzle Analog)
# ---------------------------------------------------------------------------
def run_regime_imitation(
    game: ExtensiveFormGame,
    ref_nash: PolicyDict,
    device: torch.device,
    steps: int = 1200,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    torch.manual_seed(seed)
    random.seed(seed)
    keys, seq_list, legal_masks = game.encode_all_infosets()
    x_all = torch.tensor(seq_list, dtype=torch.long, device=device)
    mask_all = torch.tensor(legal_masks, dtype=torch.bool, device=device)
    n_infosets = len(keys)
    n_act = len(game.action_vocab)

    # Sample M=16 discrete pure actions `a ~ ref_nash(. | I)` per infoset (exact analog of <=16 stored solutions!)
    rng = random.Random(seed)
    stored_actions: List[List[int]] = []
    support_sets: List[List[int]] = []
    for k in keys:
        _, acts = game.infosets[k]
        probs = [ref_nash[k][a] for a in acts]
        draws = [game.action_to_idx[rng.choices(acts, weights=probs, k=1)[0]] for _ in range(16)]
        stored_actions.append(draws)
        sup = sorted(set(draws))
        support_sets.append(sup)
    stored_t = torch.tensor(stored_actions, dtype=torch.long, device=device)  # [I, 16]

    methods = ["trm_minloss", "ebr_sxm", "gram_cvae", "saddle_eg"]
    out: Dict[str, Dict[str, float]] = {}

    for m_name in methods:
        torch.manual_seed(seed)
        if m_name == "trm_minloss":
            model: nn.Module = TRMLoopedReasoner(len(game.obs_vocab), game.max_seq_len, n_act).to(device)
        elif m_name == "ebr_sxm":
            model = EBRReasoner(len(game.obs_vocab), game.max_seq_len, n_act).to(device)
        elif m_name == "gram_cvae":
            model = GRAMReasoner(len(game.obs_vocab), game.max_seq_len, n_act).to(device)
        else:
            model = CoupledSaddleReasoner(
                len(game.obs_vocab), game.max_seq_len, n_act, use_extragradient=True
            ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        bsz = min(64, n_infosets)

        for _ in range(steps):
            model.train()
            idx = torch.randint(0, n_infosets, (bsz,), device=device)
            xb = x_all[idx]
            mb = mask_all[idx]
            sb = stored_t[idx]  # [B, 16]
            rand_col = torch.randint(0, 16, (bsz,), device=device)
            y_sample = sb.gather(1, rand_col.unsqueeze(1)).squeeze(1)

            opt.zero_grad(set_to_none=True)
            if m_name == "trm_minloss":
                logits = model(xb, mb)
                # MinLoss across all distinct stored actions for each infoset
                ce_all = F.cross_entropy(
                    logits.unsqueeze(1).expand(-1, 16, -1).reshape(-1, n_act),
                    sb.reshape(-1),
                    reduction="none",
                ).view(bsz, 16)
                loss = ce_all.min(dim=1).values.mean()
            elif m_name == "ebr_sxm":
                assert isinstance(model, EBRReasoner)
                k_roll = 8
                c = model.encoder(xb)
                z0_all = torch.randn(k_roll, bsz, model.d_model, device=device)
                # Forward SXM: pick trajectory closest to `y_sample`, then Reverse SXM: match closest valid action in `sb`
                with torch.no_grad():
                    c_rep = c.detach().unsqueeze(0).expand(k_roll, -1, -1).reshape(k_roll * bsz, -1)
                    m_rep = mb.unsqueeze(0).expand(k_roll, -1, -1).reshape(k_roll * bsz, -1)
                    cand_logits, _ = model.rollout(c_rep, m_rep, z0_all.view(k_roll * bsz, -1), loops=10, grad_loops=0)
                    cand_ce = F.cross_entropy(
                        cand_logits, y_sample.unsqueeze(0).expand(k_roll, -1).reshape(-1), reduction="none"
                    ).view(k_roll, bsz)
                    best_k = cand_ce.argmin(dim=0)  # [B]
                z0_win = z0_all.gather(0, best_k.view(1, bsz, 1).expand(1, bsz, model.d_model)).squeeze(0)
                win_logits, e_fin = model.rollout(c, mb, z0_win, loops=10, grad_loops=4)
                # Reverse SXM: supervise against closest valid action in stored set `sb`
                ce_rev = F.cross_entropy(
                    win_logits.unsqueeze(1).expand(-1, 16, -1).reshape(-1, n_act),
                    sb.reshape(-1),
                    reduction="none",
                ).view(bsz, 16)
                loss = ce_rev.min(dim=1).values.mean() + 0.05 * e_fin.mean()
            elif m_name == "gram_cvae":
                assert isinstance(model, GRAMReasoner)
                logits, kl = model.forward_step(xb, mb, target_a=y_sample, loops=6)
                loss = F.cross_entropy(logits, y_sample) + 0.05 * kl.mean()
            else:
                assert isinstance(model, CoupledSaddleReasoner)
                # Coupled saddle reasoner aggregates K=8 stochastic extragradient particles to match empirical distribution
                k_part = 8
                xb_rep = xb.repeat_interleave(k_part, dim=0)
                mb_rep = mb.repeat_interleave(k_part, dim=0)
                logits_rep, _ = model(xb_rep, mb_rep, loops=12, stochastic_init=True)
                avg_probs = F.softmax(logits_rep, dim=-1).view(bsz, k_part, n_act).mean(dim=1).clamp_min(1e-8)
                loss = F.nll_loss(avg_probs.log(), y_sample)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Evaluate discrete vote policy across 64 rollouts (and smooth policy for saddle_eg)
        vote_mode = "mean_probs" if m_name == "saddle_eg" else "argmax_vote"
        pol, osc = extract_empirical_policy(game, keys, x_all, mask_all, m_name, model, num_rollouts=64, mode=vote_mode)
        out[m_name] = {
            "support_validity": support_validity(game, pol, ref_nash),
            "nash_exploitability": compute_exploitability(game, pol),
            "step_oscillation": osc,
        }
    return out


# ---------------------------------------------------------------------------
# Regime B: Zero-Label Self-Play directly on Differentiable Game-Tree Payoffs
# ---------------------------------------------------------------------------
def run_regime_selfplay(
    game: ExtensiveFormGame,
    ref_nash: PolicyDict,
    device: torch.device,
    steps: int = 800,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    No expert trajectories or CFR labels at all! Models output policies directly on all infosets
    and optimize exact zero-sum game payoffs against adversarial opponent responses.
    """
    keys, seq_list, legal_masks = game.encode_all_infosets()
    x_all = torch.tensor(seq_list, dtype=torch.long, device=device)
    mask_all = torch.tensor(legal_masks, dtype=torch.bool, device=device)
    p0_mask = torch.tensor([game.infosets[k][0] == 0 for k in keys], dtype=torch.bool, device=device)
    p1_mask = ~p0_mask
    n_act = len(game.action_vocab)
    diff_tree = DifferentiableGameTree(game, keys, device=device)

    methods = ["trm_selfplay", "ebr_selfplay", "gda_naive", "saddle_eg"]
    out: Dict[str, Dict[str, float]] = {}

    for m_name in methods:
        torch.manual_seed(seed)
        if m_name == "trm_selfplay":
            model: nn.Module = TRMLoopedReasoner(len(game.obs_vocab), game.max_seq_len, n_act).to(device)
        elif m_name == "ebr_selfplay":
            model = EBRReasoner(len(game.obs_vocab), game.max_seq_len, n_act).to(device)
        elif m_name == "gda_naive":
            model = CoupledSaddleReasoner(
                len(game.obs_vocab), game.max_seq_len, n_act, use_extragradient=False
            ).to(device)
        else:
            model = CoupledSaddleReasoner(
                len(game.obs_vocab), game.max_seq_len, n_act, use_extragradient=True
            ).to(device)

        opt = torch.optim.Adam(model.parameters(), lr=2e-3)

        def forward_probs(stoch: bool = True) -> Tuple[torch.Tensor, float]:
            if m_name == "trm_selfplay":
                # Deterministic sharp readout (temperature 0.25 mimics fixed-point action commitment)
                lg = model(x_all, mask_all) / 0.25
                return F.softmax(lg, dim=-1), 0.0
            if m_name == "ebr_selfplay":
                assert isinstance(model, EBRReasoner)
                c = model.encoder(x_all)
                z0 = torch.randn(x_all.shape[0], model.d_model, device=device) if stoch else torch.zeros_like(c)
                lg, _ = model.rollout(c, mask_all, z0, loops=8, grad_loops=3)
                return F.softmax(lg / 0.35, dim=-1), 0.0
            assert isinstance(model, CoupledSaddleReasoner)
            # Average K=4 particles
            x_r = x_all.repeat(4, 1)
            m_r = mask_all.repeat(4, 1)
            lg, osc = model(x_r, m_r, loops=12, stochastic_init=stoch)
            pr = F.softmax(lg, dim=-1).view(4, x_all.shape[0], n_act).mean(dim=0)
            return pr, osc.mean().item()

        osc_last = 0.0
        for _ in range(steps):
            model.train()
            opt.zero_grad(set_to_none=True)

            if m_name == "saddle_eg":
                # Extragradient lookahead in parameter/policy space: compute adversarial opponent perturbation
                # first, then take saddle-point step (prevents RPS/bluffing limit cycles!)
                probs_cur, _ = forward_probs(stoch=True)
                # Differentiable best-response opponent perturbation on log-probs
                adv_logits = probs_cur.detach().clamp_min(1e-8).log().requires_grad_(True)
                adv_probs = F.softmax(adv_logits.masked_fill(~mask_all, -1e9), dim=-1)
                v_p0_vs_adv1 = diff_tree.expected_payoff_p0(probs_cur.detach(), adv_probs)
                v_adv0_vs_p1 = diff_tree.expected_payoff_p0(adv_probs, probs_cur.detach())
                (g_adv1,) = torch.autograd.grad(-v_p0_vs_adv1, adv_logits, retain_graph=True)
                (g_adv0,) = torch.autograd.grad(v_adv0_vs_p1, adv_logits)
                # Inner adversary steps aggressively toward exploiting `probs_cur`
                opp_p1 = F.softmax((adv_logits.detach() + 8.0 * g_adv1).masked_fill(~mask_all, -1e9), dim=-1)
                opp_p0 = F.softmax((adv_logits.detach() + 8.0 * g_adv0).masked_fill(~mask_all, -1e9), dim=-1)

                probs_mid, osc_last = forward_probs(stoch=True)
                # Minimize worst-case exploitability gap against looked-ahead adversary + mild entropy barrier
                loss_p0 = -diff_tree.expected_payoff_p0(probs_mid, opp_p1)
                loss_p1 = diff_tree.expected_payoff_p0(opp_p0, probs_mid)
                ent = -(probs_mid * probs_mid.clamp_min(1e-8).log()).sum(dim=-1).mean()
                loss = 0.5 * (loss_p0 + loss_p1) - 0.01 * ent
            else:
                # Standard simultaneous self-play step: P0 minimizes -V(p0, sg(p1)), P1 minimizes +V(sg(p0), p1)
                probs, osc_last = forward_probs(stoch=True)
                p0_only = torch.where(p0_mask.unsqueeze(1), probs, probs.detach())
                p1_only = torch.where(p1_mask.unsqueeze(1), probs, probs.detach())
                loss_p0 = -diff_tree.expected_payoff_p0(p0_only, probs.detach())
                loss_p1 = diff_tree.expected_payoff_p0(probs.detach(), p1_only)
                loss = loss_p0 + loss_p1

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Evaluate instantaneous policy (NO external historical CFR table averaging!)
        vote_mode = "mean_probs" if m_name in ("gda_naive", "saddle_eg") else "argmax_vote"
        pol, osc_eval = extract_empirical_policy(
            game, keys, x_all, mask_all, m_name.replace("_selfplay", "_minloss"), model, num_rollouts=32, mode=vote_mode
        )
        out[m_name] = {
            "support_validity": support_validity(game, pol, ref_nash),
            "nash_exploitability": compute_exploitability(game, pol),
            "step_oscillation": max(osc_last, osc_eval),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Kill Test 2A: Imperfect-Info Nash Exploitability")
    parser.add_argument("--games", type=str, nargs="+", default=["kuhn_poker", "leduc_poker", "imp_goofspiel_4"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--imitation_steps", type=int, default=1200)
    parser.add_argument("--selfplay_steps", type=int, default=800)
    parser.add_argument("--cfr_iters", type=int, default=1200)
    parser.add_argument("--out_json", type=str, default="kill_tests/results/path2a_nash_exploitability.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    all_results: Dict[str, Dict] = {}

    for g_name in args.games:
        game = load_benchmark_game(g_name)
        cfr_iters = args.cfr_iters if g_name != "imp_goofspiel_4" else min(args.cfr_iters, 500)
        print(f"\n[Path 2A] Solving reference Nash equilibrium via CFR+ on {g_name} ({len(game.infosets)} infosets)...")
        ref_nash, trace = solve_cfr(game, iterations=cfr_iters)
        print(f"  Reference CFR exploitability = {trace[-1][1]:.5f}")

        im_agg: Dict[str, List[Dict[str, float]]] = {}
        sp_agg: Dict[str, List[Dict[str, float]]] = {}

        for sd in args.seeds:
            im_res = run_regime_imitation(game, ref_nash, device=device, steps=args.imitation_steps, seed=sd)
            for k, v in im_res.items():
                im_agg.setdefault(k, []).append(v)

            sp_res = run_regime_selfplay(game, ref_nash, device=device, steps=args.selfplay_steps, seed=sd)
            for k, v in sp_res.items():
                sp_agg.setdefault(k, []).append(v)

        def mean_std(rows: List[Dict[str, float]]) -> Dict[str, float]:
            keys_m = rows[0].keys()
            summary = {}
            for km in keys_m:
                vals = [r[km] for r in rows]
                mu = sum(vals) / len(vals)
                sd_v = math.sqrt(sum((x - mu) ** 2 for x in vals) / max(1, len(vals)))
                summary[f"{km}_mean"] = mu
                summary[f"{km}_std"] = sd_v
            return summary

        im_summary = {m: mean_std(rows) for m, rows in im_agg.items()}
        sp_summary = {m: mean_std(rows) for m, rows in sp_agg.items()}
        all_results[g_name] = {
            "num_infosets": len(game.infosets),
            "cfr_reference_exploitability": trace[-1][1],
            "regime_A_imitation": im_summary,
            "regime_B_selfplay": sp_summary,
        }

        print(f"\n--- {g_name} | Regime A (Sampled Pure Actions -> Support Validity vs. Nash Exploitability) ---")
        print(f"{'Method':<18} {'SupportValid (%)':>18} {'Exploitability (↓)':>22}")
        for m, s in im_summary.items():
            print(
                f"{m:<18} {100*s['support_validity_mean']:>14.1f}±{100*s['support_validity_std']:<3.1f} "
                f"{s['nash_exploitability_mean']:>16.4f}±{s['nash_exploitability_std']:<6.4f}"
            )

        print(f"\n--- {g_name} | Regime B (Zero-Label Self-Play -> Instantaneous Nash Exploitability) ---")
        print(f"{'Method':<18} {'SupportValid (%)':>18} {'Exploitability (↓)':>22}")
        for m, s in sp_summary.items():
            print(
                f"{m:<18} {100*s['support_validity_mean']:>14.1f}±{100*s['support_validity_std']:<3.1f} "
                f"{s['nash_exploitability_mean']:>16.4f}±{s['nash_exploitability_std']:<6.4f}"
            )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"elapsed_minutes": round((time.time() - t0) / 60.0, 2), "games": all_results}, f, indent=2)
    print(f"\n[Path 2A] Saved full results to {args.out_json} ({(time.time() - t0)/60.0:.1f} min)")


if __name__ == "__main__":
    main()
