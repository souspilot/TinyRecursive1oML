#!/usr/bin/env python3
"""
Exhaustive Faithful Pilot on Real Lichess Chess Tactics (`mateIn1..3` train -> OOD `mateIn4..5`).

Three strictly controlled architectures (`d_model=384, n_heads=8, SwiGLU`, identical 69-token board
representation and 64x64 bilinear spatial policy head, plain Cross-Entropy + AdamW + Cosine LR):
  1. `unlooped_12l`    : 12-layer unlooped Pre-Norm Transformer (~25M params, Ruoss et al. baseline)
  2. `looped_4l_width` : Faithful 4-layer Looped Transformer at MATCHED WIDTH (~8.8M params = ~3x fewer)
                         with input re-injection, outer RMSNorm, variable T in {2,3,4,6,8}, deep supervision.
                         (`T=3` loops = 12 effective layers = exact matched FLOPs with `unlooped_12l`!)
  3. `looped_4l_ply`   : Identical ~8.8M looped Transformer + alternating `MAX/MIN` turn latent `e_turn(t % 2)`
                         + auxiliary Stockfish PV ply supervision (`m_1 [MAX], m_2 [MIN], m_3 [MAX], ...`).

Supports single-GPU (`python ...`) and NVLink DDP (`torchrun --nproc-per-node 2 ...`).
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

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * inv).type_as(x) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, use_math_attn: bool = False) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_math_attn = use_math_attn
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.use_math_attn:
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if attn_mask is not None:
                attn = attn.masked_fill(~attn_mask, float("-inf"))
            attn = F.softmax(attn.float(), dim=-1).to(q.dtype)
            y = torch.matmul(attn, v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        return self.proj(y.transpose(1, 2).contiguous().view(b, n, c))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_hidden: int, use_math_attn: bool = False) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = SelfAttention(dim, n_heads, use_math_attn=use_math_attn)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_hidden)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class SpatialMoveHead(nn.Module):
    """Bilinear `(from_square, to_square)` policy head over the 64 board square tokens -> `[B, 4096]`."""

    def __init__(self, dim: int, proj_dim: int = 128) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.q_from = nn.Linear(dim, proj_dim, bias=False)
        self.k_to = nn.Linear(dim, proj_dim, bias=False)
        self.scale = 1.0 / math.sqrt(proj_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        sq = self.norm(h[:, :64, :])  # [B, 64, D]
        q = self.q_from(sq)  # [B, 64, P]
        k = self.k_to(sq)  # [B, 64, P]
        logits = torch.bmm(q, k.transpose(1, 2)) * self.scale  # [B, 64, 64]
        return logits.reshape(h.shape[0], 4096)


class UnloopedChessTransformer(nn.Module):
    """
    Faithful 12-layer unlooped Chess Transformer (~21.4M params, Ruoss et al. style).
    When `use_pv_aux=True` (`unlooped_12l_pv`), adds auxiliary spatial PV heads predicting
    `m_1..m_5` from layers 4, 6, 8, 10, 12 so it receives the exact same Stockfish PV supervision
    signal as `looped_4l_ply`.
    """

    def __init__(
        self,
        vocab_size: int = 24,
        seq_len: int = 69,
        d_model: int = 384,
        n_heads: int = 8,
        mlp_hidden: int = 1024,
        n_layers: int = 12,
        use_pv_aux: bool = False,
        pv_tap_mode: str = "progressive",
    ) -> None:
        super().__init__()
        self.use_pv_aux = use_pv_aux
        self.pv_tap_mode = pv_tap_mode
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(n_layers)])
        self.head = SpatialMoveHead(d_model)
        if use_pv_aux:
            if pv_tap_mode == "final":
                # All 5 PV heads read out from the final layer (no early-layer bottleneck!)
                self.pv_tap_layers = {}
            elif n_layers == 20:
                # Tap layers 4, 8, 12, 16, 20 (1-indexed) -> exact 4 layers per ply matching looped_4l!
                self.pv_tap_layers = {3: 0, 7: 1, 11: 2, 15: 3, 19: 4}
            else:
                # Tap layers 4, 6, 8, 10, 12 (1-indexed) to predict PV plies 0, 1, 2, 3, 4
                self.pv_tap_layers = {3: 0, 5: 1, 7: 2, 9: 3, 11: 4}
            self.pv_heads = nn.ModuleList([SpatialMoveHead(d_model) for _ in range(5)])

    def forward(
        self,
        boards: torch.Tensor,
        loops: int = 3,
        grad_loops: int = 4,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, List[Tuple[int, torch.Tensor]]]:
        h = self.emb(boards) + self.pos
        aux_outputs: List[Tuple[int, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            h = blk(h)
            if return_aux and self.use_pv_aux and idx in self.pv_tap_layers:
                ply_col = self.pv_tap_layers[idx]
                aux_outputs.append((ply_col, self.pv_heads[ply_col](h)))
        if return_aux and self.use_pv_aux and self.pv_tap_mode == "final":
            for ply_col in range(5):
                aux_outputs.append((ply_col, self.pv_heads[ply_col](h)))
        return self.head(h), aux_outputs


class LoopedChessTransformer(nn.Module):
    """
    Faithful 4-layer Looped Chess Transformer (~7.5M params = ~2.85x fewer than `unlooped_12l`):
      Supports the full 2x2 ablation over `(use_ply_turn, use_pv_aux)`:
        - `looped_4l_width`     : use_ply_turn=False, use_pv_aux=False
        - `looped_4l_turn_only` : use_ply_turn=True,  use_pv_aux=False
        - `looped_4l_pv_noturn` : use_ply_turn=False, use_pv_aux=True
        - `looped_4l_ply`       : use_ply_turn=True,  use_pv_aux=True
    """

    def __init__(
        self,
        vocab_size: int = 24,
        seq_len: int = 69,
        d_model: int = 384,
        n_heads: int = 8,
        mlp_hidden: int = 1024,
        core_layers: int = 4,
        use_ply_turn: bool = False,
        use_pv_aux: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_ply_turn = use_ply_turn
        self.use_pv_aux = use_ply_turn if use_pv_aux is None else use_pv_aux
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.register_buffer("z0", torch.zeros(1, seq_len, d_model))
        self.adapter = nn.Linear(2 * d_model, d_model, bias=False)
        if self.use_ply_turn:
            # 2-state turn latent: 0 = MAX (active solver), 1 = MIN (opponent refutation)
            self.turn_emb = nn.Embedding(2, d_model)
        if self.use_pv_aux:
            self.ply_head = SpatialMoveHead(d_model)
        self.core = nn.ModuleList([TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(core_layers)])
        self.outer_norm = RMSNorm(d_model)
        self.head = SpatialMoveHead(d_model)

    def _step(self, z: torch.Tensor, e_x: torch.Tensor, ply_idx: int) -> torch.Tensor:
        h = self.adapter(torch.cat([z, e_x], dim=-1))
        if self.use_ply_turn:
            t_id = torch.tensor(ply_idx % 2, device=z.device, dtype=torch.long)
            h = h + self.turn_emb(t_id).view(1, 1, self.d_model)
        for blk in self.core:
            h = blk(h)
        return self.outer_norm(h)

    def forward(
        self,
        boards: torch.Tensor,
        loops: int = 6,
        grad_loops: int = 4,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, List[Tuple[int, torch.Tensor]]]:
        e_x = self.emb(boards) + self.pos
        z = self.z0.expand(boards.shape[0], -1, -1)
        no_grad_steps = max(0, loops - grad_loops) if torch.is_grad_enabled() else loops
        mid_step = max(no_grad_steps + 1, loops - max(1, grad_loops // 2)) if loops > 1 else 1
        aux_outputs: List[Tuple[int, torch.Tensor]] = []

        for t in range(1, loops + 1):
            if t <= no_grad_steps:
                with torch.no_grad():
                    z = self._step(z, e_x, ply_idx=t - 1)
                z = z.detach()
            else:
                z = self._step(z, e_x, ply_idx=t - 1)
            if return_aux and (not torch.is_grad_enabled() or t > no_grad_steps):
                if self.use_pv_aux and t <= 8:
                    aux_outputs.append((t - 1, self.ply_head(z)))
                elif (not self.use_pv_aux) and t == mid_step:
                    aux_outputs.append((0, self.head(z)))

        return self.head(z), aux_outputs


def _ebr_rms_norm(z: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    inv = z.float().square().mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return (z.float() * inv).to(z.dtype)


def _ebr_sphere(z: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    rms = z.float().square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(eps)
    return (z.float() / rms).to(z.dtype)


class EBRChessTransformer(nn.Module):
    """
    Faithful Energy-Based Reasoner (`wwillchen/ebr`, arXiv:2611.08977) on Lichess Chess Tactics:
      - Scalar energy `E(z, x) = sum_cells PerCellEnergyHead(Transformer_4L(z + e_x))`
      - Conservative descent microstep: `z <- sphere(rms_norm(z) + noise - alpha * dE/dz)`
      - Uses explicit math attention so second-order `autograd.grad(..., create_graph=True)` works in bf16.
      - Supports both `ebr_4l_root` (`use_pv_aux=False`) and `ebr_4l_pv` (`use_pv_aux=True`)!
    """

    def __init__(
        self,
        vocab_size: int = 24,
        seq_len: int = 69,
        d_model: int = 384,
        n_heads: int = 8,
        mlp_hidden: int = 1024,
        core_layers: int = 4,
        use_pv_aux: bool = False,
        noise_scale: float = 0.05,
        init_step_size: float = 50.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.use_pv_aux = use_pv_aux
        self.noise_scale = noise_scale
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.core = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_hidden, use_math_attn=True) for _ in range(core_layers)]
        )
        # Exact PerCellEnergyHead from wwillchen/ebr/models/energy.py
        self.energy_hidden = nn.Linear(d_model, d_model, bias=True)
        self.energy_output = nn.Linear(d_model, 1, bias=False)
        # Learnable positive descent step size alpha (initialized to match EBR gradient scale)
        self.log_step_size = nn.Parameter(torch.tensor(math.log(init_step_size), dtype=torch.float32))
        self.head = SpatialMoveHead(d_model)
        if self.use_pv_aux:
            self.ply_head = SpatialMoveHead(d_model)

    def _energy(self, z: torch.Tensor, e_x: torch.Tensor) -> torch.Tensor:
        h = z + e_x
        for blk in self.core:
            h = blk(h)
        e_cell = self.energy_output(F.silu(self.energy_hidden(h)))
        return e_cell.float().squeeze(-1).sum(dim=1)  # [B]

    def _step(self, z: torch.Tensor, e_x: torch.Tensor, graded: bool) -> torch.Tensor:
        with torch.enable_grad():
            v = _ebr_rms_norm(z)
            if self.training and self.noise_scale > 0.0:
                v = v + torch.randn_like(v) * self.noise_scale
            if not v.requires_grad:
                v = v.detach().requires_grad_(True)
            energy = self._energy(v, e_x)
            grad = torch.autograd.grad(energy.sum(), v, create_graph=graded)[0]
            alpha = self.log_step_size.exp().clamp(0.1, 2000.0).to(v.dtype)
            if self.training:
                # EBR step-size jitter U[0.85, 1.15] per row
                jitter = torch.empty((z.shape[0], 1, 1), device=z.device, dtype=v.dtype).uniform_(0.85, 1.15)
                alpha = alpha * jitter
            z_next = _ebr_sphere(v - alpha * grad)
        return z_next if graded else z_next.detach()

    def forward(
        self,
        boards: torch.Tensor,
        loops: int = 6,
        grad_loops: int = 4,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, List[Tuple[int, torch.Tensor]]]:
        e_x = self.emb(boards) + self.pos
        if self.training:
            z = _ebr_sphere(torch.randn_like(e_x))
        else:
            gen = torch.Generator(device=e_x.device).manual_seed(0)
            z = _ebr_sphere(torch.randn(e_x.shape, device=e_x.device, dtype=e_x.dtype, generator=gen))

        no_grad_steps = max(0, loops - grad_loops) if torch.is_grad_enabled() else loops
        mid_step = max(no_grad_steps + 1, loops - max(1, grad_loops // 2)) if loops > 1 else 1
        aux_outputs: List[Tuple[int, torch.Tensor]] = []

        for t in range(1, loops + 1):
            graded = self.training and torch.is_grad_enabled() and (t > no_grad_steps)
            z = self._step(z, e_x, graded=graded)
            if return_aux and (not torch.is_grad_enabled() or t > no_grad_steps):
                if self.use_pv_aux and t <= 8:
                    aux_outputs.append((t - 1, self.ply_head(z)))
                elif (not self.use_pv_aux) and t == mid_step:
                    aux_outputs.append((0, self.head(z)))

        return self.head(z), aux_outputs


class CoTChessTransformer(nn.Module):
    """
    Fair, Zero-Shortcut Explicit Autoregressive Token-CoT Baseline (`unlooped_12l_cot_think`, ~21.5M params):
      - Prefix-LM 12-layer Transformer: bidirectional over 69 board tokens, causal over PV move tokens
        `[BOS, m_1, m_2, m_3, m_4]`.
      - Uses the EXACT same `SpatialMoveHead` conditioned on `(h_board[:, :64] + h_cot_k)` (zero param bloat!).
      - Training (teacher-forced, ZERO copy shortcut):
          `BOS -> p1` (full root loss weight 1.0)
          `m_1 -> p2`, `m_2 -> p3`, `m_3 -> p4`, `m_4 -> p5` (aux PV loss weight `aux_weight`)
      - Inference (true autoregressive greedy rollout): generates `p1..p8` one token at a time!
    """

    def __init__(
        self,
        vocab_size: int = 24,
        seq_len: int = 69,
        d_model: int = 384,
        n_heads: int = 8,
        mlp_hidden: int = 1024,
        n_layers: int = 12,
        cot_steps: int = 5,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.cot_steps = cot_steps
        self.max_eval_steps = 8
        self.use_pv_aux = True
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len + self.max_eval_steps, d_model) * 0.02)
        self.from_emb = nn.Embedding(64, d_model)
        self.to_emb = nn.Embedding(64, d_model)
        self.bos_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pad_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(n_layers)])
        self.head = SpatialMoveHead(d_model)

    def _embed_moves(self, moves: torch.Tensor) -> torch.Tensor:
        valid = moves >= 0
        safe = moves.clamp(min=0)
        mv_e = self.from_emb(safe // 64) + self.to_emb(safe % 64)
        pad = self.pad_emb.expand_as(mv_e)
        return torch.where(valid.unsqueeze(-1), mv_e, pad)

    def _prefix_mask(self, total_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.ones((total_len, total_len), dtype=torch.bool, device=device)
        cot_len = total_len - self.seq_len
        if cot_len > 0:
            mask[: self.seq_len, self.seq_len :] = False
            causal = torch.tril(torch.ones((cot_len, cot_len), dtype=torch.bool, device=device))
            mask[self.seq_len :, self.seq_len :] = causal
        return mask

    def _run_blocks(self, h: torch.Tensor) -> torch.Tensor:
        mask = self._prefix_mask(h.shape[1], h.device)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask)
        return h

    def _move_logits(self, h_board_sq: torch.Tensor, h_cot_tok: torch.Tensor) -> torch.Tensor:
        # Condition the 64 board square representations on the current CoT token state
        return self.head(h_board_sq + h_cot_tok.unsqueeze(1))

    def forward(
        self,
        boards: torch.Tensor,
        loops: int = 3,
        grad_loops: int = 4,
        return_aux: bool = False,
        pv_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[int, torch.Tensor]]]:
        b = boards.shape[0]
        board_e = self.emb(boards)
        bos = self.bos_emb.expand(b, 1, -1)

        if self.training and pv_targets is not None:
            # Teacher-forced [board(69), BOS, m1, m2, m3, m4]: BOS->p1 (root), m1..m4->p2..p5 (aux)
            mv_e = self._embed_moves(pv_targets[:, : self.cot_steps - 1])
            x = torch.cat([board_e, bos, mv_e], dim=1) + self.pos[:, : self.seq_len + self.cot_steps, :]
            h = self._run_blocks(x)
            h_sq = h[:, :64, :]
            root_logits = self._move_logits(h_sq, h[:, self.seq_len, :])
            aux_outputs: List[Tuple[int, torch.Tensor]] = []
            if return_aux:
                for k in range(1, self.cot_steps):
                    aux_outputs.append((k, self._move_logits(h_sq, h[:, self.seq_len + k, :])))
            return root_logits, aux_outputs

        # Inference: fast single forward when only root move needed, or true autoregressive rollout if return_aux=True!
        if not return_aux:
            seq = torch.cat([board_e, bos], dim=1) + self.pos[:, : self.seq_len + 1, :]
            h = self._run_blocks(seq)
            return self._move_logits(h[:, :64, :], h[:, -1, :]), []

        cot_tokens: List[torch.Tensor] = [bos]
        aux_outputs = []
        root_logits: Optional[torch.Tensor] = None
        for k in range(self.max_eval_steps):
            seq = torch.cat([board_e] + cot_tokens, dim=1)
            seq = seq + self.pos[:, : seq.shape[1], :]
            h = self._run_blocks(seq)
            lg_k = self._move_logits(h[:, :64, :], h[:, -1, :])
            if k == 0:
                root_logits = lg_k
            aux_outputs.append((k, lg_k))
            pred_mv = lg_k.argmax(dim=-1)
            cot_tokens.append(self._embed_moves(pred_mv.unsqueeze(1)))
        assert root_logits is not None
        return root_logits, aux_outputs


def build_chess_model(arch: str, d_model: int = 384, n_heads: int = 8, mlp_hidden: int = 1024) -> nn.Module:
    if arch == "unlooped_12l":
        return UnloopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, n_layers=12, use_pv_aux=False
        )
    if arch == "unlooped_12l_pv":
        return UnloopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, n_layers=12, use_pv_aux=True, pv_tap_mode="progressive"
        )
    if arch == "unlooped_12l_pv_final":
        return UnloopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, n_layers=12, use_pv_aux=True, pv_tap_mode="final"
        )
    if arch == "unlooped_20l_pv":
        return UnloopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, n_layers=20, use_pv_aux=True, pv_tap_mode="progressive"
        )
    if arch == "unlooped_12l_cot_think":
        return CoTChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, n_layers=12, cot_steps=5
        )
    if arch == "looped_4l_width":
        return LoopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, core_layers=4, use_ply_turn=False, use_pv_aux=False
        )
    if arch == "looped_4l_turn_only":
        return LoopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, core_layers=4, use_ply_turn=True, use_pv_aux=False
        )
    if arch == "looped_4l_pv_noturn":
        return LoopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, core_layers=4, use_ply_turn=False, use_pv_aux=True
        )
    if arch == "looped_4l_ply":
        return LoopedChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, core_layers=4, use_ply_turn=True, use_pv_aux=True
        )
    if arch == "ebr_4l_root":
        return EBRChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, core_layers=4, use_pv_aux=False
        )
    if arch == "ebr_4l_pv":
        return EBRChessTransformer(
            d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, core_layers=4, use_pv_aux=True
        )
    raise ValueError(f"Unknown arch: {arch}")


def load_npz_split(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    data = np.load(path)
    boards = torch.from_numpy(data["boards"].astype(np.int64))
    pv = torch.from_numpy(data["pv_moves"].astype(np.int64))
    return boards, pv


@torch.no_grad()
def evaluate_split(
    raw_model: nn.Module,
    boards: torch.Tensor,
    pv: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    loops: int = 6,
    batch_size: int = 512,
) -> Dict[str, float]:
    raw_model.eval()
    n = boards.shape[0]
    top1_ok = 0
    top3_ok = 0
    loss_sum = 0.0
    use_amp = device.type == "cuda"

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = boards[s:e].to(device, non_blocking=True)
        yb = pv[s:e, 0].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = raw_model(xb, loops=loops, grad_loops=0, return_aux=False)
        lg = logits.float()
        loss_sum += F.cross_entropy(lg, yb, reduction="sum").item()
        top3 = lg.topk(3, dim=-1).indices
        top1_ok += int((top3[:, 0] == yb).sum().item())
        top3_ok += int((top3 == yb.unsqueeze(1)).any(dim=1).sum().item())

    return {
        "top1": top1_ok / max(1, n),
        "top3": top3_ok / max(1, n),
        "ce": loss_sum / max(1, n),
    }


def summarize_chess_results(results_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(results_dir, "chess_*.json")))
    if not files:
        print(f"No chess_*.json files found in {results_dir}")
        return

    by_arch: Dict[str, List[Dict]] = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        by_arch.setdefault(d["arch"], []).append(d)

    print("\n" + "=" * 114)
    print("LICHESS CHESS TACTICS — FAITHFUL UNLOOPED vs. LOOPED vs. ALTERNATING-PLY SUMMARY (Best Checkpoint)")
    print("=" * 114)
    print(
        f"{'Arch':<22} {'Params':>7} {'Seeds':>5} {'ID-Short':>10} {'ID-Med':>10} "
        f"{'OOD-Mate4':>11} {'OOD-Mate5+':>11} | {'Mate4@T3':>9} {'Mate4@T8':>9} {'Mate4@T16':>10}"
    )
    print("-" * 118)
    for arch in [
        "unlooped_12l",
        "unlooped_12l_pv",
        "unlooped_12l_pv_final",
        "unlooped_20l_pv",
        "unlooped_12l_cot_think",
        "ebr_4l_root",
        "ebr_4l_pv",
        "looped_4l_width",
        "looped_4l_turn_only",
        "looped_4l_pv_noturn",
        "looped_4l_ply",
    ] + sorted(
        k
        for k in by_arch
        if k
        not in {
            "unlooped_12l",
            "unlooped_12l_pv",
            "unlooped_12l_pv_final",
            "unlooped_20l_pv",
            "unlooped_12l_cot_think",
            "ebr_4l_root",
            "ebr_4l_pv",
            "looped_4l_width",
            "looped_4l_turn_only",
            "looped_4l_pv_noturn",
            "looped_4l_ply",
        }
    ):
        runs = by_arch.get(arch, [])
        if not runs:
            continue

        def avg(vals: List[float]) -> float:
            return 100.0 * sum(vals) / max(1, len(vals))

        p_m = runs[0]["params"] / 1e6
        id_s = avg([r["best_eval"]["test_id_short"]["top1"] for r in runs])
        id_m = avg([r["best_eval"]["test_id_med"]["top1"] for r in runs])
        oo4 = avg([r["best_eval"]["test_ood_mate4"]["top1"] for r in runs])
        oo5 = avg([r["best_eval"]["test_ood_mate5"]["top1"] for r in runs])

        def mate4_t(tv: int) -> str:
            k = f"T={tv}"
            if k not in runs[0]["test_time_scaling"]:
                return f"{oo4:>8.1f}%"
            v = avg([r["test_time_scaling"][k]["test_ood_mate4"]["top1"] for r in runs])
            return f"{v:>8.1f}%"

        print(
            f"{arch:<22} {p_m:>6.1f}M {len(runs):>5d} {id_s:>9.1f}% {id_m:>9.1f}% "
            f"{oo4:>10.1f}% {oo5:>10.1f}% | {mate4_t(3):>9} {mate4_t(8):>9} {mate4_t(16):>10}"
        )
    print("=" * 118 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lichess Chess Tactics Faithful Pilot")
    parser.add_argument(
        "--arch",
        type=str,
        default="looped_4l_width",
        choices=[
            "unlooped_12l",
            "unlooped_12l_pv",
            "unlooped_12l_pv_final",
            "unlooped_20l_pv",
            "unlooped_12l_cot_think",
            "ebr_4l_root",
            "ebr_4l_pv",
            "looped_4l_width",
            "looped_4l_turn_only",
            "looped_4l_pv_noturn",
            "looped_4l_ply",
        ],
    )
    parser.add_argument("--summarize_dir", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="experiments/chess_tactics/data")
    parser.add_argument("--out_dir", type=str, default="experiments/chess_tactics/results")
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--global_batch_size", type=int, default=512)
    parser.add_argument("--eval_every", type=int, default=15000)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_hidden", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--aux_weight", type=float, default=0.25)
    parser.add_argument("--grad_loops", type=int, default=4)
    parser.add_argument("--max_train_plies", type=int, default=8, help="Filter train puzzles to <= K plies (e.g. 3 for mateIn1..2 only)")
    parser.add_argument("--pv_keep_frac", type=float, default=1.0, help="Fraction of train puzzles keeping PV plies p2..p5 (e.g. 0.01, 0.05, 0.10)")
    parser.add_argument("--train_npz", type=str, default=None, help="Optional custom train .npz (e.g. self-play pseudo-PV)")
    parser.add_argument("--tag_suffix", type=str, default="", help="Optional suffix for saved files/summary (e.g. _g8 or _3ply)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Synthetic in-memory smoke test (no Lichess files needed)")
    args = parser.parse_args()

    if args.summarize_dir:
        summarize_chess_results(args.summarize_dir)
        return

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", device_id=device)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank, world_size = 0, 1
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    t0 = time.time()

    if args.smoke:
        args.steps = 8
        args.global_batch_size = 32
        args.eval_every = 8
        args.d_model = 64
        args.n_heads = 4
        args.mlp_hidden = 128
        train_b = torch.randint(0, 24, (128, 69))
        train_pv = torch.randint(0, 4096, (128, 8))
        test_splits = {
            name: (torch.randint(0, 24, (32, 69)), torch.randint(0, 4096, (32, 8)))
            for name in ("test_id_short", "test_id_med", "test_ood_mate4", "test_ood_mate5")
        }
    else:
        train_path = args.train_npz if args.train_npz else os.path.join(args.data_dir, "train.npz")
        train_b, train_pv = load_npz_split(train_path)
        if args.max_train_plies < 8:
            n_valid = (train_pv >= 0).sum(dim=1)
            keep = n_valid <= args.max_train_plies
            train_b = train_b[keep]
            train_pv = train_pv[keep].clone()
            train_pv[:, args.max_train_plies :] = -1
            if rank == 0:
                print(f"[Filter] max_train_plies={args.max_train_plies}: kept {train_b.shape[0]} train puzzles", flush=True)
        if args.pv_keep_frac < 1.0:
            gen_pv = torch.Generator().manual_seed(args.seed + 999)
            keep_pv = torch.rand(train_pv.shape[0], generator=gen_pv) < args.pv_keep_frac
            train_pv = train_pv.clone()
            train_pv[~keep_pv, 1:] = -1
            if rank == 0:
                print(
                    f"[Sparse PV] pv_keep_frac={args.pv_keep_frac:.3f}: kept p2..p5 on "
                    f"{int(keep_pv.sum().item())}/{train_pv.shape[0]} train puzzles (100% root p1 kept)",
                    flush=True,
                )
        test_splits = {
            name: load_npz_split(os.path.join(args.data_dir, f"{name}.npz"))
            for name in ("test_id_short", "test_id_med", "test_ood_mate4", "test_ood_mate5")
        }

    raw_model = build_chess_model(
        args.arch, d_model=args.d_model, n_heads=args.n_heads, mlp_hidden=args.mlp_hidden
    ).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    is_looped = args.arch.startswith(("looped_", "ebr_"))
    use_aux_in_train = is_looped or bool(getattr(raw_model, "use_pv_aux", False))

    if rank == 0:
        print(
            f"[Chess Tactics] arch={args.arch} | params={n_params/1e6:.2f}M | steps={args.steps} "
            f"| gbs={args.global_batch_size} | world={world_size} | dev={device} | seed={args.seed}",
            flush=True,
        )

    model: nn.Module = (
        DDP(raw_model, device_ids=[device.index], find_unused_parameters=is_looped) if world_size > 1 else raw_model
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda"

    local_bsz = max(1, args.global_batch_size // world_size)
    n_train = train_b.shape[0]
    curve: List[Dict] = []
    best_id_med = -1.0
    best_step = 0
    best_eval: Dict[str, Dict[str, float]] = {}
    best_state = copy.deepcopy(raw_model.state_dict()) if rank == 0 else None

    for step in range(1, args.steps + 1):
        model.train()
        warmup = max(1, int(0.03 * args.steps))
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        idx = torch.randint(0, n_train, (local_bsz,))
        xb = train_b[idx].to(device, non_blocking=True)
        pvb = train_pv[idx].to(device, non_blocking=True)
        y_root = pvb[:, 0]

        # Synchronize loop depth across DDP ranks so all ranks execute the exact same autograd graph
        if is_looped:
            loop_choices = (2, 3, 4, 6, 8)
            train_loops = loop_choices[(step * 131 + args.seed) % len(loop_choices)]
        else:
            train_loops = 3

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if args.arch == "unlooped_12l_cot_think":
                root_logits, aux_list = model(
                    xb, loops=train_loops, grad_loops=args.grad_loops, return_aux=use_aux_in_train, pv_targets=pvb
                )
            else:
                root_logits, aux_list = model(
                    xb, loops=train_loops, grad_loops=args.grad_loops, return_aux=use_aux_in_train
                )
            loss = F.cross_entropy(root_logits.float(), y_root)
            if aux_list:
                aux_terms: List[torch.Tensor] = []
                zero_touch = torch.tensor(0.0, device=device)
                for ply_col, aux_lg in aux_list:
                    zero_touch = zero_touch + 0.0 * aux_lg.float().sum()
                    tgt = pvb[:, ply_col]
                    valid = tgt >= 0
                    if bool(valid.any()):
                        aux_terms.append(F.cross_entropy(aux_lg.float()[valid], tgt[valid]))
                loss = loss + zero_touch
                if aux_terms:
                    loss = loss + args.aux_weight * (sum(aux_terms) / len(aux_terms))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if rank == 0 and (step % max(1, args.eval_every // 3) == 0 or step == 1):
            print(
                f"  step {step:6d}/{args.steps} | loss={loss.item():.4f} | lr={lr_now:.2e} "
                f"| elapsed={(time.time()-t0)/60.0:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                eval_now = {
                    sname: evaluate_split(raw_model, sb, spv, device, amp_dtype, loops=6)
                    for sname, (sb, spv) in test_splits.items()
                }
                id_med_acc = eval_now["test_id_med"]["top1"]
                if id_med_acc > best_id_med:
                    best_id_med = id_med_acc
                    best_step = step
                    best_eval = eval_now
                    best_state = copy.deepcopy(raw_model.state_dict())
                mins = (time.time() - t0) / 60.0
                curve.append({"step": step, "elapsed_min": round(mins, 2), "eval": eval_now})
                print(
                    f"  [Eval @{step:6d} | {mins:.1f}m] "
                    f"ID-Short={100*eval_now['test_id_short']['top1']:.1f}% | "
                    f"ID-Med={100*eval_now['test_id_med']['top1']:.1f}% | "
                    f"OOD-Mate4={100*eval_now['test_ood_mate4']['top1']:.1f}% | "
                    f"OOD-Mate5+={100*eval_now['test_ood_mate5']['top1']:.1f}%",
                    flush=True,
                )
            if world_size > 1:
                dist.barrier()

    # Final Test-Time Loop Scaling Sweep on BEST checkpoint (selected strictly on ID-Med!)
    if rank == 0:
        assert best_state is not None
        raw_model.load_state_dict(best_state)
        sweep = [3] if not is_looped else ([1, 3, 6] if args.smoke else [1, 2, 3, 4, 6, 8, 12, 16])
        scaling: Dict[str, Dict[str, Dict[str, float]]] = {}
        print(f"\n[Best-Ckpt (@step {best_step}) Test-Time Loop Scaling | {args.arch} seed={args.seed}]", flush=True)
        for t_ev in sweep:
            ev_t = {
                sname: evaluate_split(raw_model, sb, spv, device, amp_dtype, loops=t_ev)
                for sname, (sb, spv) in test_splits.items()
            }
            scaling[f"T={t_ev}"] = ev_t
            print(
                f"  T={t_ev:2d} | ID-Short={100*ev_t['test_id_short']['top1']:.1f}% | "
                f"ID-Med={100*ev_t['test_id_med']['top1']:.1f}% | "
                f"OOD-Mate4={100*ev_t['test_ood_mate4']['top1']:.1f}% | "
                f"OOD-Mate5+={100*ev_t['test_ood_mate5']['top1']:.1f}%",
                flush=True,
            )

        if not args.smoke:
            os.makedirs(args.out_dir, exist_ok=True)
            arch_tag = f"{args.arch}{args.tag_suffix}"
            ckpt_path = os.path.join(args.out_dir, f"chess_{arch_tag}_seed{args.seed}_best.pt")
            torch.save({"arch": args.arch, "arch_tag": arch_tag, "step": best_step, "state_dict": best_state}, ckpt_path)
            out_path = os.path.join(args.out_dir, f"chess_{arch_tag}_seed{args.seed}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "arch": arch_tag,
                        "params": n_params,
                        "seed": args.seed,
                        "steps": args.steps,
                        "best_step": best_step,
                        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
                        "best_eval": best_eval,
                        "curve": curve,
                        "test_time_scaling": scaling,
                    },
                    f,
                    indent=2,
                )
            print(f"[Chess Tactics] Saved {out_path} and {ckpt_path}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
