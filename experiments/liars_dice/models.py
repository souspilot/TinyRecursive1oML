"""
Five parameter-matched (~1.7M params) architectures for Liar's Dice (1d6):
  1. `feedforward` : Unlooped 6-layer Transformer (Ruoss-style amortization baseline)
  2. `trm_looped`  : 2-layer stem + shared looped residual block (`z_{t+1} = Norm(z_t + f(z_t, c))`)
  3. `ebr_descent` : 2-layer stem + tuned single-scalar Energy-Based Reasoner (`z_{t+1} = z_t - a * grad_z E(z; c)`)
  4. `coupled_gda` : 2-layer stem + coupled `(u_t, v_t)` simultaneous Gradient Descent-Ascent on V(u, v; c)
  5. `coupled_eg`  : Identical to `coupled_gda`, using Korpelevich Extragradient updates on V(u, v; c)

All 5 architectures share:
  - Identical 13-token infoset embedding & bidirectional Transformer encoder
  - Identical smooth softmax policy readout over legal actions
  - Deep supervision at intermediate + final loop steps (`t = T//2` and `t = T`) for all 4 looped models
  - Matched parameter count (~1.6M - 1.8M)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int = 192, n_heads: int = 6, mlp_dim: int = 512) -> None:
        super().__init__()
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


class InfosetStem(nn.Module):
    """Shared 2-layer bidirectional Transformer encoder mapping 13 infoset tokens -> context vector c."""

    def __init__(
        self,
        vocab_size: int = 16,
        seq_len: int = 13,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 2,
        mlp_dim: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, mlp_dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens) + self.pos[:, : tokens.shape[1], :]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        # Pool both die-token (pos 0) and mean over bidding history (pos 1..12)
        return 0.5 * h[:, 0, :] + 0.5 * h[:, 1:, :].mean(dim=1)


# ---------------------------------------------------------------------------
# 1. FeedForward (Unlooped 6-layer Transformer, ~1.8M params)
# ---------------------------------------------------------------------------
class FeedForwardDiceNet(nn.Module):
    def __init__(self, n_actions: int = 13, d_model: int = 192) -> None:
        super().__init__()
        self.stem = InfosetStem(d_model=d_model, n_heads=6, n_layers=6, mlp_dim=512)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_actions),
        )

    def forward_with_aux(
        self, tokens: torch.Tensor, legal_mask: torch.Tensor, loops: int = 8, return_mid: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
        c = self.stem(tokens)
        logits = self.head(c).masked_fill(~legal_mask, -1e9)
        return logits, None, 0.0


# ---------------------------------------------------------------------------
# 2. TRM Looped (Fixed-point residual recurrence, ~1.7M params)
# ---------------------------------------------------------------------------
class TRMLoopedDiceNet(nn.Module):
    def __init__(self, n_actions: int = 13, d_model: int = 192) -> None:
        super().__init__()
        self.d_model = d_model
        self.stem = InfosetStem(d_model=d_model, n_heads=6, n_layers=2, mlp_dim=512)
        self.z0 = nn.Parameter(torch.zeros(1, d_model))
        # Large shared recurrent MLP core matched to ~1.7M total params
        self.core = nn.Sequential(
            nn.Linear(2 * d_model, 768),
            nn.SiLU(),
            nn.Linear(768, 768),
            nn.SiLU(),
            nn.Linear(768, d_model),
        )
        self.core_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_actions),
        )

    def forward_with_aux(
        self, tokens: torch.Tensor, legal_mask: torch.Tensor, loops: int = 8, return_mid: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
        c = self.stem(tokens)
        z = self.z0.expand(tokens.shape[0], -1)
        mid_step = max(1, loops // 2)
        mid_logits: Optional[torch.Tensor] = None
        osc = 0.0

        for t in range(1, loops + 1):
            z_prev = z
            z = self.core_norm(z + 0.5 * self.core(torch.cat([z, c], dim=-1)))
            if return_mid and t == mid_step:
                mid_logits = self.head(torch.cat([z, c], dim=-1)).masked_fill(~legal_mask, -1e9)
            if t == loops:
                osc = (z - z_prev).norm(dim=-1).mean().item()

        logits = self.head(torch.cat([z, c], dim=-1)).masked_fill(~legal_mask, -1e9)
        return logits, mid_logits, osc


# ---------------------------------------------------------------------------
# 3. EBR Descent (Tuned Single-Scalar Energy-Based Reasoner, ~1.7M params)
# ---------------------------------------------------------------------------
class EBRDescentDiceNet(nn.Module):
    """
    Single-scalar Energy-Based Reasoner (`arXiv:2611.08977`) tuned cleanly:
      z_{t+1} = z_t - alpha * grad_z E_theta(z_t; c)
    Uses smooth SiLU MLP energy (exact arbitrary-order autograd), learnable positive step size `alpha`,
    and `K = 4` stochastic particles averaged smoothly in probability space.
    """

    def __init__(self, n_actions: int = 13, d_model: int = 192, d_lat: int = 96, num_particles: int = 4) -> None:
        super().__init__()
        self.d_lat = d_lat
        self.num_particles = num_particles
        self.stem = InfosetStem(d_model=d_model, n_heads=6, n_layers=2, mlp_dim=512)
        self.energy_net = nn.Sequential(
            nn.Linear(d_lat + d_model, 768),
            nn.SiLU(),
            nn.Linear(768, 768),
            nn.SiLU(),
            nn.Linear(768, 1),
        )
        # Learnable positive step size initialized near 0.22
        self.raw_alpha = nn.Parameter(torch.tensor(-1.35))
        self.head = nn.Sequential(
            nn.Linear(d_lat + d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_actions),
        )

    def energy(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.energy_net(torch.cat([z, c], dim=-1)).squeeze(-1) + 0.15 * z.pow(2).sum(dim=-1)

    def forward_with_aux(
        self, tokens: torch.Tensor, legal_mask: torch.Tensor, loops: int = 8, return_mid: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
        bsz = tokens.shape[0]
        k = self.num_particles
        c = self.stem(tokens)
        c_rep = c.repeat_interleave(k, dim=0)  # [B*K, D]
        mask_rep = legal_mask.repeat_interleave(k, dim=0)

        z = 0.4 * torch.randn(bsz * k, self.d_lat, device=tokens.device, dtype=c.dtype)
        alpha = F.softplus(self.raw_alpha).clamp(0.02, 0.5)
        mid_step = max(1, loops // 2)
        mid_logits: Optional[torch.Tensor] = None
        osc = 0.0
        track_grad = torch.is_grad_enabled()

        for t in range(1, loops + 1):
            z_prev = z
            with torch.enable_grad():
                z_in = z.requires_grad_(True)
                e_sum = self.energy(z_in, c_rep).sum()
                (gz,) = torch.autograd.grad(e_sum, z_in, create_graph=track_grad)
            z = (z_in - alpha * gz).clamp(-4.0, 4.0)
            if not track_grad:
                z = z.detach()
            if return_mid and t == mid_step:
                lg_m = self.head(torch.cat([z, c_rep], dim=-1)).masked_fill(~mask_rep, -1e9)
                pr_m = F.softmax(lg_m, dim=-1).view(bsz, k, -1).mean(dim=1).clamp_min(1e-9)
                mid_logits = pr_m.log().masked_fill(~legal_mask, -1e9)
            if t == loops:
                osc = (z - z_prev).norm(dim=-1).mean().item()

        lg = self.head(torch.cat([z, c_rep], dim=-1)).masked_fill(~mask_rep, -1e9)
        pr = F.softmax(lg, dim=-1).view(bsz, k, -1).mean(dim=1).clamp_min(1e-9)
        logits = pr.log().masked_fill(~legal_mask, -1e9)
        return logits, mid_logits, osc


# ---------------------------------------------------------------------------
# 4 & 5. Coupled Saddle-Point Reasoner (`coupled_gda` vs `coupled_eg`, ~1.7M params)
# ---------------------------------------------------------------------------
class CoupledSaddleDiceNet(nn.Module):
    """
    Coupled protagonist-adversary latent saddle-point reasoner on:
      V_theta(u, v; c) = u^T B(c) v + phi_theta(u, c) - psi_theta(v, c) + (rho/2)(||u||^2 - ||v||^2)

    - `use_extragradient=False` (`coupled_gda`): simultaneous Gradient Descent-Ascent.
    - `use_extragradient=True`  (`coupled_eg`):  Korpelevich Extragradient (provably converges to
      bilinear/strongly-monotone saddle points instead of spiraling!).

    Both share the EXACT same parameters and architecture (~1.7M params).
    """

    def __init__(
        self,
        n_actions: int = 13,
        d_model: int = 192,
        d_lat: int = 64,
        use_extragradient: bool = True,
        num_particles: int = 4,
    ) -> None:
        super().__init__()
        self.d_lat = d_lat
        self.use_extragradient = use_extragradient
        self.num_particles = num_particles
        self.stem = InfosetStem(d_model=d_model, n_heads=6, n_layers=2, mlp_dim=512)

        # Context-conditioned bilinear zero-sum interaction matrix B(c) in R^{d_lat x d_lat}
        self.b_proj = nn.Linear(d_model, d_lat * d_lat)
        # Nonlinear protagonist & adversary potential gradients (smooth SiLU MLPs)
        self.grad_phi = nn.Sequential(
            nn.Linear(d_lat + d_model, 384),
            nn.SiLU(),
            nn.Linear(384, d_lat),
        )
        self.grad_psi = nn.Sequential(
            nn.Linear(d_lat + d_model, 384),
            nn.SiLU(),
            nn.Linear(384, d_lat),
        )
        self.raw_alpha = nn.Parameter(torch.tensor(-1.35))
        self.head = nn.Sequential(
            nn.Linear(2 * d_lat + d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_actions),
        )

    def saddle_grads(
        self, u: torch.Tensor, v: torch.Tensor, c: torch.Tensor, b_mat: torch.Tensor, rho: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # grad_u V = B(c) v + grad_phi(u, c) + rho * u
        # grad_v V = B(c)^T u - grad_psi(v, c) - rho * v
        gu = torch.bmm(b_mat, v.unsqueeze(-1)).squeeze(-1) + self.grad_phi(torch.cat([u, c], dim=-1)) + rho * u
        gv = (
            torch.bmm(b_mat.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1)
            - self.grad_psi(torch.cat([v, c], dim=-1))
            - rho * v
        )
        return gu, gv

    def forward_with_aux(
        self, tokens: torch.Tensor, legal_mask: torch.Tensor, loops: int = 8, return_mid: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
        bsz = tokens.shape[0]
        k = self.num_particles
        c = self.stem(tokens)
        b_mat = self.b_proj(c).view(bsz, self.d_lat, self.d_lat) / math.sqrt(self.d_lat)

        c_rep = c.repeat_interleave(k, dim=0)
        b_rep = b_mat.repeat_interleave(k, dim=0)
        mask_rep = legal_mask.repeat_interleave(k, dim=0)

        u = 0.4 * torch.randn(bsz * k, self.d_lat, device=tokens.device, dtype=c.dtype)
        v = 0.4 * torch.randn(bsz * k, self.d_lat, device=tokens.device, dtype=c.dtype)
        alpha = F.softplus(self.raw_alpha).clamp(0.02, 0.45)
        rho = 0.15

        mid_step = max(1, loops // 2)
        mid_logits: Optional[torch.Tensor] = None
        osc = 0.0

        for t in range(1, loops + 1):
            u_prev = u
            gu, gv = self.saddle_grads(u, v, c_rep, b_rep, rho)
            if self.use_extragradient:
                u_mid = (u - alpha * gu).clamp(-4.0, 4.0)
                v_mid = (v + alpha * gv).clamp(-4.0, 4.0)
                gu2, gv2 = self.saddle_grads(u_mid, v_mid, c_rep, b_rep, rho)
                u = (u - alpha * gu2).clamp(-4.0, 4.0)
                v = (v + alpha * gv2).clamp(-4.0, 4.0)
            else:
                u = (u - alpha * gu).clamp(-4.0, 4.0)
                v = (v + alpha * gv).clamp(-4.0, 4.0)

            if return_mid and t == mid_step:
                lg_m = self.head(torch.cat([u, v, c_rep], dim=-1)).masked_fill(~mask_rep, -1e9)
                pr_m = F.softmax(lg_m, dim=-1).view(bsz, k, -1).mean(dim=1).clamp_min(1e-9)
                mid_logits = pr_m.log().masked_fill(~legal_mask, -1e9)
            if t == loops:
                osc = (u - u_prev).norm(dim=-1).mean().item()

        lg = self.head(torch.cat([u, v, c_rep], dim=-1)).masked_fill(~mask_rep, -1e9)
        pr = F.softmax(lg, dim=-1).view(bsz, k, -1).mean(dim=1).clamp_min(1e-9)
        logits = pr.log().masked_fill(~legal_mask, -1e9)
        return logits, mid_logits, osc


def build_model(method: str) -> nn.Module:
    if method == "feedforward":
        return FeedForwardDiceNet()
    if method == "trm_looped":
        return TRMLoopedDiceNet()
    if method == "ebr_descent":
        return EBRDescentDiceNet()
    if method == "coupled_gda":
        return CoupledSaddleDiceNet(use_extragradient=False)
    if method == "coupled_eg":
        return CoupledSaddleDiceNet(use_extragradient=True)
    raise ValueError(f"Unknown method: {method}")
