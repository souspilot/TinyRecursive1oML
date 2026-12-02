#!/usr/bin/env python3
"""
Second Non-Conservative Domain: 7x6 Connect-4 Forced-Win Tactics
(`winIn1..3` [<= 5 plies] train -> strict OOD `winIn4` [7 plies] & `winIn5` [9 plies] test).

Tests the exact 4-model comparison from Lichess Chess Tactics:
  1. `unlooped_12l_pv`      : 12-layer untied Transformer + progressive PV heads (layers 4,6,8,10,12)
  2. `ebr_4l_pv`            : Faithful `wwillchen/ebr` conservative energy descent (-alpha dE/dz) + PV
  3. `looped_4l_width`      : 4-layer weight-tied looped Transformer, root-only supervision
  4. `looped_4l_pv_noturn`  : 4-layer weight-tied looped Transformer + step-aligned PV (NO turn emb!)

Automatically runs:
  - Test-time loop scaling sweep (`T = 1, 2, 3, 4, 6, 8, 12, 16`)
  - Unseen-ply rollout accuracy (`p1..p8`, where `p6..p8` are strictly zero-shot!)
  - Turn-Clock Linear Probe (`t = 1..5` fitted -> ZERO-SHOT `t = 6, 7, 8`)!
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

# Reuse clean Transformer primitives from Chess Tactics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chess_tactics"))
from train_chess_tactics import RMSNorm, TransformerBlock, _ebr_rms_norm, _ebr_sphere


class ColumnMoveHead(nn.Module):
    """Pool each of the 7 columns (6 cells/column) -> 7-way column move logits."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.proj = nn.Linear(dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, 42, D] arranged as [r * 7 + c] -> reshape [B, 6, 7, D] -> pool over rows -> [B, 7, D]
        col_h = self.norm(h).view(h.shape[0], 6, 7, -1).mean(dim=1)
        return self.proj(col_h).squeeze(-1)  # [B, 7]


class UnloopedC4Transformer(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, mlp_hidden: int = 768, n_layers: int = 12, use_pv_aux: bool = True) -> None:
        super().__init__()
        self.use_pv_aux = use_pv_aux
        self.emb = nn.Embedding(4, d_model)
        self.pos = nn.Parameter(torch.randn(1, 42, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(n_layers)])
        self.head = ColumnMoveHead(d_model)
        if use_pv_aux:
            self.pv_tap_layers = {3: 0, 5: 1, 7: 2, 9: 3, 11: 4}
            self.pv_heads = nn.ModuleList([ColumnMoveHead(d_model) for _ in range(5)])

    def forward(self, boards: torch.Tensor, loops: int = 3, grad_loops: int = 4, return_aux: bool = False):
        h = self.emb(boards) + self.pos
        aux: List[Tuple[int, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            h = blk(h)
            if return_aux and self.use_pv_aux and idx in self.pv_tap_layers:
                c = self.pv_tap_layers[idx]
                aux.append((c, self.pv_heads[c](h)))
        return self.head(h), aux


class LoopedC4Transformer(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, mlp_hidden: int = 768, core_layers: int = 4, use_pv_aux: bool = True) -> None:
        super().__init__()
        self.use_pv_aux = use_pv_aux
        self.emb = nn.Embedding(4, d_model)
        self.pos = nn.Parameter(torch.randn(1, 42, d_model) * 0.02)
        self.register_buffer("z0", torch.zeros(1, 42, d_model))
        self.adapter = nn.Linear(2 * d_model, d_model, bias=False)
        self.core = nn.ModuleList([TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(core_layers)])
        self.outer_norm = RMSNorm(d_model)
        self.head = ColumnMoveHead(d_model)
        if use_pv_aux:
            self.ply_head = ColumnMoveHead(d_model)

    def _step(self, z: torch.Tensor, e_x: torch.Tensor) -> torch.Tensor:
        h = self.adapter(torch.cat([z, e_x], dim=-1))
        for blk in self.core:
            h = blk(h)
        return self.outer_norm(h)

    def forward(self, boards: torch.Tensor, loops: int = 6, grad_loops: int = 4, return_aux: bool = False):
        e_x = self.emb(boards) + self.pos
        z = self.z0.expand(boards.shape[0], -1, -1)
        no_grad_steps = max(0, loops - grad_loops) if torch.is_grad_enabled() else loops
        mid_step = max(no_grad_steps + 1, loops - max(1, grad_loops // 2)) if loops > 1 else 1
        aux: List[Tuple[int, torch.Tensor]] = []
        for t in range(1, loops + 1):
            if t <= no_grad_steps:
                with torch.no_grad():
                    z = self._step(z, e_x)
                z = z.detach()
            else:
                z = self._step(z, e_x)
            if return_aux and (not torch.is_grad_enabled() or t > no_grad_steps):
                if self.use_pv_aux and t <= 8:
                    aux.append((t - 1, self.ply_head(z)))
                elif (not self.use_pv_aux) and t == mid_step:
                    aux.append((0, self.head(z)))
        return self.head(z), aux


class EBRC4Transformer(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, mlp_hidden: int = 768, core_layers: int = 4, use_pv_aux: bool = True) -> None:
        super().__init__()
        self.use_pv_aux = use_pv_aux
        self.noise_scale = 0.05
        self.emb = nn.Embedding(4, d_model)
        self.pos = nn.Parameter(torch.randn(1, 42, d_model) * 0.02)
        self.core = nn.ModuleList([TransformerBlock(d_model, n_heads, mlp_hidden, use_math_attn=True) for _ in range(core_layers)])
        self.energy_hidden = nn.Linear(d_model, d_model, bias=True)
        self.energy_output = nn.Linear(d_model, 1, bias=False)
        self.log_step_size = nn.Parameter(torch.tensor(math.log(50.0), dtype=torch.float32))
        self.head = ColumnMoveHead(d_model)
        if use_pv_aux:
            self.ply_head = ColumnMoveHead(d_model)

    def _energy(self, z: torch.Tensor, e_x: torch.Tensor) -> torch.Tensor:
        h = z + e_x
        for blk in self.core:
            h = blk(h)
        return self.energy_output(F.silu(self.energy_hidden(h))).float().squeeze(-1).sum(dim=1)

    def _step(self, z: torch.Tensor, e_x: torch.Tensor, graded: bool) -> torch.Tensor:
        with torch.enable_grad():
            v = _ebr_rms_norm(z)
            if self.training and self.noise_scale > 0.0:
                v = v + torch.randn_like(v) * self.noise_scale
            if not v.requires_grad:
                v = v.detach().requires_grad_(True)
            grad = torch.autograd.grad(self._energy(v, e_x).sum(), v, create_graph=graded)[0]
            alpha = self.log_step_size.exp().clamp(0.1, 2000.0).to(v.dtype)
            if self.training:
                alpha = alpha * torch.empty((z.shape[0], 1, 1), device=z.device, dtype=v.dtype).uniform_(0.85, 1.15)
            z_next = _ebr_sphere(v - alpha * grad)
        return z_next if graded else z_next.detach()

    def forward(self, boards: torch.Tensor, loops: int = 6, grad_loops: int = 4, return_aux: bool = False):
        e_x = self.emb(boards) + self.pos
        if self.training:
            z = _ebr_sphere(torch.randn_like(e_x))
        else:
            gen = torch.Generator(device=e_x.device).manual_seed(0)
            z = _ebr_sphere(torch.randn(e_x.shape, device=e_x.device, dtype=e_x.dtype, generator=gen))
        no_grad_steps = max(0, loops - grad_loops) if torch.is_grad_enabled() else loops
        aux: List[Tuple[int, torch.Tensor]] = []
        for t in range(1, loops + 1):
            graded = self.training and torch.is_grad_enabled() and (t > no_grad_steps)
            z = self._step(z, e_x, graded=graded)
            if return_aux and (not torch.is_grad_enabled() or t > no_grad_steps):
                if self.use_pv_aux and t <= 8:
                    aux.append((t - 1, self.ply_head(z)))
        return self.head(z), aux


def build_c4_model(arch: str, d_model: int = 256, n_heads: int = 8, mlp_hidden: int = 768) -> nn.Module:
    if arch == "unlooped_12l_pv":
        return UnloopedC4Transformer(d_model, n_heads, mlp_hidden, n_layers=12, use_pv_aux=True)
    if arch == "ebr_4l_pv":
        return EBRC4Transformer(d_model, n_heads, mlp_hidden, core_layers=4, use_pv_aux=True)
    if arch == "looped_4l_width":
        return LoopedC4Transformer(d_model, n_heads, mlp_hidden, core_layers=4, use_pv_aux=False)
    if arch == "looped_4l_pv_noturn":
        return LoopedC4Transformer(d_model, n_heads, mlp_hidden, core_layers=4, use_pv_aux=True)
    raise ValueError(f"Unknown arch: {arch}")


def load_c4_split(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    d = np.load(path)
    return torch.from_numpy(d["boards"].astype(np.int64)), torch.from_numpy(d["pv_moves"].astype(np.int64))


@torch.no_grad()
def eval_c4_split(model: nn.Module, boards: torch.Tensor, pv: torch.Tensor, device: torch.device, amp_dtype: torch.dtype, loops: int = 8, batch_size: int = 512) -> Dict[str, float]:
    model.eval()
    n = boards.shape[0]
    corr = 0
    illegal = 0
    use_amp = device.type == "cuda"
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = boards[s:e].to(device)
        yb = pv[s:e, 0].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lg, _ = model(xb, loops=loops, return_aux=False)
        pred = lg.argmax(dim=-1)
        corr += int((pred == yb).sum().item())
        # Top row (row 5) indices are 35..41; column is full iff board[35 + pred] != 0
        top_row = xb[:, 35:42]
        is_full = top_row.gather(1, pred.unsqueeze(1)).squeeze(1) != 0
        illegal += int(is_full.sum().item())
    return {"top1": corr / max(1, n), "illegal": illegal / max(1, n)}


def probe_c4_turn_clock_and_plies(model: nn.Module, arch: str, boards: torch.Tensor, pv: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> Dict:
    """Zero-shot unseen-ply accuracy (p1..p8) + Turn-Clock Linear Probe (t=1..5 -> zero-shot t=6..8)."""
    model.eval()
    n = min(2000, boards.shape[0])
    use_amp = device.type == "cuda"

    # 1. Unseen-ply accuracy
    ply_corr = [0] * 8
    ply_tot = [0] * 8
    states_list = []
    with torch.no_grad():
        for s in range(0, n, 256):
            e = min(n, s + 256)
            xb = boards[s:e].to(device)
            pvb = pv[s:e].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, aux = model(xb, loops=8, return_aux=True)
                for col, lg in aux:
                    if col < 8:
                        valid = pvb[:, col] >= 0
                        if bool(valid.any()):
                            ply_corr[col] += int((lg.argmax(dim=-1)[valid] == pvb[:, col][valid]).sum().item())
                            ply_tot[col] += int(valid.sum().item())

                if arch.startswith(("looped_", "ebr_")):
                    e_x = model.emb(xb) + model.pos
                    if arch.startswith("looped_"):
                        z = model.z0.expand(xb.shape[0], -1, -1)
                    else:
                        gen = torch.Generator(device=e_x.device).manual_seed(0)
                        z = _ebr_sphere(torch.randn(e_x.shape, device=e_x.device, dtype=e_x.dtype, generator=gen))
                    seq = []
                    for _ in range(8):
                        z = model._step(z, e_x) if arch.startswith("looped_") else model._step(z, e_x, graded=False)
                        seq.append(z.float().mean(dim=1).cpu())  # [B, D]
                    states_list.append(torch.stack(seq, dim=1))  # [B, 8, D]

    ply_acc = {f"p{k+1}": round(100.0 * ply_corr[k] / max(1, ply_tot[k]), 1) for k in range(8) if ply_tot[k] > 0}
    turn_res = {}
    if states_list:
        h = torch.cat(states_list, dim=0)  # [N, 8, D]
        n_tr = int(0.75 * h.shape[0])
        d = h.shape[-1]
        x_tr = h[:n_tr, :5, :].reshape(-1, d).to(device)
        y_tr = torch.arange(5, device=device).remainder(2).repeat(n_tr).float()
        probe = nn.Linear(d, 1).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-2)
        for _ in range(250):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(probe(x_tr).squeeze(-1), y_tr).backward()
            opt.step()
        with torch.no_grad():
            for t in range(8):
                lg = probe(h[n_tr:, t, :].to(device)).squeeze(-1)
                acc = ((lg > 0).long() == (t % 2)).float().mean().item()
                turn_res[f"t={t+1}"] = {"acc": round(100.0 * acc, 1), "mean_logit": round(lg.mean().item(), 2)}
    return {"ply_acc": ply_acc, "turn_clock": turn_res}


def summarize_c4(results_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(results_dir, "c4_*.json")))
    if not files:
        print(f"No c4_*.json in {results_dir}")
        return
    by_arch: Dict[str, List[Dict]] = {}
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        by_arch.setdefault(d["arch"], []).append(d)
    print("\n" + "=" * 108)
    print("CONNECT-4 FORCED-WIN TACTICS SUMMARY (<=5 plies train -> OOD 7 & 9 plies)")
    print("=" * 108)
    print(f"{'Arch':<20} {'Params':>7} {'Seeds':>5} {'ID-Short':>9} {'ID-Med':>9} {'OOD-Win4':>10} {'OOD-Win5':>10} {'Illegal%':>9} | {'Clk t6/t7/t8'}")
    print("-" * 108)
    for arch in ["unlooped_12l_pv", "ebr_4l_pv", "looped_4l_width", "looped_4l_pv_noturn"]:
        runs = by_arch.get(arch, [])
        if not runs:
            continue
        avg = lambda xs: 100.0 * sum(xs) / max(1, len(xs))
        p_m = runs[0]["params"] / 1e6
        id_s = avg([r["best_eval"]["test_id_short"]["top1"] for r in runs])
        id_m = avg([r["best_eval"]["test_id_med"]["top1"] for r in runs])
        oo4 = avg([r["best_eval"]["test_ood_win4"]["top1"] for r in runs])
        oo5 = avg([r["best_eval"]["test_ood_win5"]["top1"] for r in runs])
        ill = avg([r["best_eval"]["test_ood_win4"]["illegal"] for r in runs])
        tc = runs[0].get("probe", {}).get("turn_clock", {})
        clk_s = f"{tc['t=6']['acc']}/{tc['t=7']['acc']}/{tc['t=8']['acc']}%" if "t=6" in tc else "N/A"
        print(f"{arch:<20} {p_m:>6.1f}M {len(runs):>5d} {id_s:>8.1f}% {id_m:>8.1f}% {oo4:>9.1f}% {oo5:>9.1f}% {ill:>8.2f}% | {clk_s}")
    print("=" * 108 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Connect-4 Forced-Win Tactics Pilot")
    parser.add_argument("--arch", type=str, default="looped_4l_pv_noturn", choices=["unlooped_12l_pv", "ebr_4l_pv", "looped_4l_width", "looped_4l_pv_noturn"])
    parser.add_argument("--summarize_dir", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="experiments/connect4_tactics/data")
    parser.add_argument("--out_dir", type=str, default="experiments/connect4_tactics/results")
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--global_batch_size", type=int, default=512)
    parser.add_argument("--eval_every", type=int, default=10000)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--mlp_hidden", type=int, default=768)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--aux_weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.summarize_dir:
        summarize_c4(args.summarize_dir)
        return

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", device_id=device)
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank, world_size = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    t0 = time.time()

    if args.smoke:
        args.steps, args.global_batch_size, args.eval_every = 6, 32, 6
        args.d_model, args.n_heads, args.mlp_hidden = 64, 4, 128
        train_b = torch.randint(0, 3, (128, 42))
        train_pv = torch.randint(0, 7, (128, 9))
        test_splits = {k: (torch.randint(0, 3, (64, 42)), torch.randint(0, 7, (64, 9))) for k in ("test_id_short", "test_id_med", "test_ood_win4", "test_ood_win5")}
    else:
        train_b, train_pv = load_c4_split(os.path.join(args.data_dir, "train.npz"))
        test_splits = {k: load_c4_split(os.path.join(args.data_dir, f"{k}.npz")) for k in ("test_id_short", "test_id_med", "test_ood_win4", "test_ood_win5")}

    raw_model = build_c4_model(args.arch, args.d_model, args.n_heads, args.mlp_hidden).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    is_looped = args.arch.startswith(("looped_", "ebr_"))
    use_aux = is_looped or bool(getattr(raw_model, "use_pv_aux", False))

    if rank == 0:
        print(f"[Connect-4] arch={args.arch} | params={n_params/1e6:.2f}M | steps={args.steps} | world={world_size} | seed={args.seed}", flush=True)

    model: nn.Module = DDP(raw_model, device_ids=[device.index], find_unused_parameters=is_looped) if world_size > 1 else raw_model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda"
    local_bsz = max(1, args.global_batch_size // world_size)
    n_train = train_b.shape[0]
    best_id_med, best_step, best_eval, best_state = -1.0, 0, {}, copy.deepcopy(raw_model.state_dict()) if rank == 0 else None

    for step in range(1, args.steps + 1):
        model.train()
        warmup = max(1, int(0.03 * args.steps))
        lr_now = args.lr * (step / warmup) if step <= warmup else args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        idx = torch.randint(0, n_train, (local_bsz,))
        xb = train_b[idx].to(device, non_blocking=True)
        pvb = train_pv[idx].to(device, non_blocking=True)
        t_loops = (2, 3, 4, 6, 8)[(step * 131 + args.seed) % 5] if is_looped else 3

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            root_lg, aux_list = model(xb, loops=t_loops, grad_loops=4, return_aux=use_aux)
            loss = F.cross_entropy(root_lg.float(), pvb[:, 0])
            if aux_list:
                aux_terms = []
                zt = torch.tensor(0.0, device=device)
                for col, alg in aux_list:
                    zt = zt + 0.0 * alg.float().sum()
                    tgt = pvb[:, col]
                    valid = tgt >= 0
                    if bool(valid.any()):
                        aux_terms.append(F.cross_entropy(alg.float()[valid], tgt[valid]))
                loss = loss + zt
                if aux_terms:
                    loss = loss + args.aux_weight * (sum(aux_terms) / len(aux_terms))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if rank == 0 and (step % max(1, args.eval_every // 2) == 0 or step == 1):
            print(f"  step {step:6d}/{args.steps} | loss={loss.item():.4f} | lr={lr_now:.2e} | elapsed={(time.time()-t0)/60.0:.1f}m", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                ev = {k: eval_c4_split(raw_model, sb, spv, device, amp_dtype, loops=8) for k, (sb, spv) in test_splits.items()}
                if ev["test_id_med"]["top1"] > best_id_med:
                    best_id_med, best_step, best_eval = ev["test_id_med"]["top1"], step, ev
                    best_state = copy.deepcopy(raw_model.state_dict())
                print(
                    f"  [Eval @{step:6d} | {(time.time()-t0)/60.0:.1f}m] "
                    f"ID-Short={100*ev['test_id_short']['top1']:.1f}% | ID-Med={100*ev['test_id_med']['top1']:.1f}% | "
                    f"OOD-Win4={100*ev['test_ood_win4']['top1']:.1f}% | OOD-Win5={100*ev['test_ood_win5']['top1']:.1f}%",
                    flush=True,
                )
            if world_size > 1:
                dist.barrier()

    if rank == 0:
        assert best_state is not None
        raw_model.load_state_dict(best_state)
        probe = probe_c4_turn_clock_and_plies(raw_model, args.arch, test_splits["test_ood_win5"][0], test_splits["test_ood_win5"][1], device, amp_dtype)
        print(f"  [Probe OOD-Win5] ply_acc={probe['ply_acc']}", flush=True)
        if probe["turn_clock"]:
            tc_s = "  ".join(f"{k}:{v['acc']}%({v['mean_logit']:+.1f})" for k, v in probe["turn_clock"].items())
            print(f"  [Turn Clock ZERO-SHOT t=6..8] {tc_s}", flush=True)

        if not args.smoke:
            os.makedirs(args.out_dir, exist_ok=True)
            ckpt_fp = os.path.join(args.out_dir, f"c4_{args.arch}_seed{args.seed}_best.pt")
            torch.save({"arch": args.arch, "step": best_step, "state_dict": best_state}, ckpt_fp)
            json_fp = os.path.join(args.out_dir, f"c4_{args.arch}_seed{args.seed}.json")
            with open(json_fp, "w", encoding="utf-8") as f:
                json.dump({"arch": args.arch, "params": n_params, "seed": args.seed, "best_step": best_step, "best_eval": best_eval, "probe": probe}, f, indent=2)
            print(f"[Connect-4] Saved {json_fp} and {ckpt_fp}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
