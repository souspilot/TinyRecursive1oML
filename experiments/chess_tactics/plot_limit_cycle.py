#!/usr/bin/env python3
"""
Extract 2D PCA Latent Trajectories (Z_1 -> Z_8) for Chess & Connect-4 + `p7 != p5` Novelty Check!
Compares:
  - `looped_4l_pv_noturn` (self-sustaining period-2 limit cycle across t=1..8)
  - `ebr_4l_pv`           (zig-zags t=1..5, then collapses to a fixed point at t=6..8)
  - `looped_4l_width`     (collapses immediately to a fixed point at t=2..8)

Saves raw PCA coordinates to `.json` and (if matplotlib is installed) a publication-ready `.png`/`.pdf`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

from probe_mechanisms import collect_latent_states, load_ckpt_model
from train_chess_tactics import load_npz_split


def pca_2d(mean_traj: np.ndarray) -> Tuple[np.ndarray, List[float]]:
    """Project `[8, D]` mean trajectory onto its top-2 principal components."""
    x = mean_traj - mean_traj.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    var = (s ** 2) / max(1e-12, (s ** 2).sum())
    coords = x @ vt[:2].T  # [8, 2]
    return coords, [round(float(var[0]), 3), round(float(var[1]), 3)]


@torch.no_grad()
def check_p7_novelty(ckpt_fp: str, boards_np: np.ndarray, pv_np: np.ndarray, device: torch.device, amp_dtype: torch.dtype) -> Dict[str, float]:
    """Check how often predicted `p7` is a genuinely NEW move (`p7_pred != p5_pred`) vs echoing `p5`."""
    model, arch, _ = load_ckpt_model(ckpt_fp, device)
    use_amp = device.type == "cuda"
    xb = torch.from_numpy(boards_np[:1000].astype(np.int64)).to(device)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        _, aux = model(xb, loops=8, return_aux=True)
    by_col = {c: lg.float().argmax(dim=-1).cpu().numpy() for c, lg in aux}
    if 4 not in by_col or 6 not in by_col:
        return {}
    p5_pred, p7_pred = by_col[4], by_col[6]
    p7_true = pv_np[:1000, 6]
    valid = p7_true >= 0
    if not valid.any():
        return {}
    p5_v, p7_v, t7_v = p5_pred[valid], p7_pred[valid], p7_true[valid]
    novel_frac = float((p7_v != p5_v).mean())
    acc_all = float((p7_v == t7_v).mean())
    acc_novel = float(((p7_v == t7_v) & (p7_v != p5_v)).mean())
    acc_echo = float(((p7_v == t7_v) & (p7_v == p5_v)).mean())
    return {
        "p7_top1%": round(100.0 * acc_all, 2),
        "p7_diff_from_p5%": round(100.0 * novel_frac, 1),
        "p7_correct_AND_new%": round(100.0 * acc_novel, 2),
        "p7_correct_BY_echo_p5%": round(100.0 * acc_echo, 2),
    }


@torch.no_grad()
def collect_c4_mean_traj(ckpt_fp: str, boards_t: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> np.ndarray:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "connect4_tactics"))
    from train_connect4_tactics import build_c4_model
    from train_chess_tactics import _ebr_sphere

    blob = torch.load(ckpt_fp, map_location="cpu", weights_only=False)
    arch = blob["arch"]
    sd = blob["state_dict"]
    d_model = int(sd["emb.weight"].shape[1])
    mlp_hidden = int(sd[next(k for k in sd if k.endswith(".mlp.w1.weight"))].shape[0])
    model = build_c4_model(arch, d_model=d_model, n_heads=8, mlp_hidden=mlp_hidden).to(device)
    model.load_state_dict(sd)
    model.eval()

    use_amp = device.type == "cuda"
    xb = boards_t[:500].to(device)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        e_x = model.emb(xb) + model.pos
        if arch.startswith("looped_"):
            z = model.z0.expand(xb.shape[0], -1, -1)
        else:
            gen = torch.Generator(device=e_x.device).manual_seed(0)
            z = _ebr_sphere(torch.randn(e_x.shape, device=e_x.device, dtype=e_x.dtype, generator=gen))
        means = []
        for _ in range(8):
            z = model._step(z, e_x) if arch.startswith("looped_") else model._step(z, e_x, graded=False)
            means.append(z.float().mean(dim=(0, 1)).cpu().numpy())
    return np.stack(means, axis=0)  # [8, D]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 2D PCA Limit-Cycle Trajectories + p7 Novelty Check")
    parser.add_argument("--out_dir", type=str, default="experiments/chess_tactics/results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    b_chess, pv_chess = load_npz_split("experiments/chess_tactics/data/test_ood_mate5.npz")
    boards_np, pv_np = b_chess[:500].numpy(), pv_chess[:1000].numpy()

    chess_specs = [
        ("Chess: Looped + PV (Limit Cycle)", "experiments/chess_tactics/results/chess_looped_4l_pv_noturn_seed43_best.pt"),
        ("Chess: EBR + PV (Fixed-Pt Collapse)", "experiments/chess_tactics/results/chess_ebr_4l_pv_seed42_best.pt"),
        ("Chess: Looped Root-Only (Fixed Pt)", "experiments/chess_tactics/results/chess_looped_4l_width_seed43_best.pt"),
    ]
    c4_specs = [
        ("Connect-4: Looped + PV (Limit Cycle)", "experiments/connect4_tactics/results/c4_looped_4l_pv_noturn_seed42_best.pt"),
        ("Connect-4: EBR + PV (Fixed-Pt Collapse)", "experiments/connect4_tactics/results/c4_ebr_4l_pv_seed42_best.pt"),
        ("Connect-4: Looped Root-Only (Fixed Pt)", "experiments/connect4_tactics/results/c4_looped_4l_width_seed42_best.pt"),
    ]

    summary: Dict = {"chess_pca": {}, "c4_pca": {}, "p7_novelty": {}}

    print("=== Chess 2D PCA Trajectories & p7 != p5 Novelty Check ===")
    for title, fp in chess_specs:
        if not os.path.exists(fp):
            continue
        model, arch, _ = load_ckpt_model(fp, device)
        st = collect_latent_states(model, arch, boards_np, device, amp_dtype, max_loops=8)
        mean_traj = st.mean(dim=(0, 2)).numpy()  # [8, D]
        coords, evr = pca_2d(mean_traj)
        summary["chess_pca"][title] = {"coords": coords.round(4).tolist(), "explained_var": evr}
        print(f"  {title}: var={evr} | t1..t8 PC1={[round(float(c), 2) for c in coords[:, 0]]}")
        if "pv" in fp:
            nov = check_p7_novelty(fp, b_chess.numpy(), pv_np, device, amp_dtype)
            summary["p7_novelty"][title] = nov
            print(f"    -> p7 novelty: {nov}")

    c4_data_fp = "experiments/connect4_tactics/data/test_ood_win5.npz"
    if os.path.exists(c4_data_fp):
        print("\n=== Connect-4 2D PCA Trajectories ===")
        c4_b = torch.from_numpy(np.load(c4_data_fp)["boards"].astype(np.int64))
        for title, fp in c4_specs:
            if not os.path.exists(fp):
                continue
            mean_traj = collect_c4_mean_traj(fp, c4_b, device, amp_dtype)
            coords, evr = pca_2d(mean_traj)
            summary["c4_pca"][title] = {"coords": coords.round(4).tolist(), "explained_var": evr}
            print(f"  {title}: var={evr} | t1..t8 PC1={[round(float(c), 2) for c in coords[:, 0]]}")

    os.makedirs(args.out_dir, exist_ok=True)
    json_fp = os.path.join(args.out_dir, "limit_cycle_trajectories.json")
    with open(json_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {json_fp}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = [r for r in [summary["chess_pca"], summary["c4_pca"]] if r]
        fig, axes = plt.subplots(len(rows), 3, figsize=(13.5, 4.2 * len(rows)), squeeze=False)
        for r_idx, row_dict in enumerate(rows):
            for c_idx, (title, rec) in enumerate(row_dict.items()):
                ax = axes[r_idx][c_idx]
                pts = np.array(rec["coords"])
                # Seen t=1..5 solid blue, unseen t=6..8 dashed red
                ax.plot(pts[:5, 0], pts[:5, 1], "-o", color="#1f77b4", lw=2.0, ms=7, label="Seen (t=1..5)")
                ax.plot(pts[4:, 0], pts[4:, 1], "--s", color="#d62728", lw=2.0, ms=7, label="Zero-shot (t=6..8)")
                for t in range(8):
                    ax.annotate(f"t{t+1}", (pts[t, 0], pts[t, 1]), textcoords="offset points", xytext=(5, 5), fontsize=9, fontweight="bold")
                evr = rec["explained_var"]
                ax.set_title(f"{title}\n(PC1={100*evr[0]:.0f}%, PC2={100*evr[1]:.0f}%)", fontsize=10)
                ax.grid(alpha=0.3)
                if r_idx == 0 and c_idx == 0:
                    ax.legend(fontsize=8, loc="best")
        plt.tight_layout()
        png_fp = os.path.join(args.out_dir, "limit_cycle_trajectories.png")
        pdf_fp = os.path.join(args.out_dir, "limit_cycle_trajectories.pdf")
        plt.savefig(png_fp, dpi=220)
        plt.savefig(pdf_fp)
        print(f"Saved figures: {png_fp} and {pdf_fp}")
    except Exception as exc:
        print(f"Skipping matplotlib plot ({exc})")


if __name__ == "__main__":
    main()
