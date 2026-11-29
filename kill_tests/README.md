# Gatekeeping Kill Tests (`kill-tests` branch)

Two self-contained experimental suites designed to run in parallel on **two 2×A100-80GB jobs** so we can decide cleanly between **Path 1 (Recurrent-Depth LLM Latent Branching)** and **Path 2 (Saddle-Point / Minimax Recurrent Game Reasoners)** before committing full project compute.

---

## 1. One-Time Login-Node Download & Pre-Build (~3–5 min)

Run once on a node with internet access (reuses your existing `trm` Python environment; only `transformers` is needed on top of `requirements.txt`):

```bash
bash kill_tests/download_assets.sh
```

What this caches locally under `kill_tests/assets/` for offline compute nodes:
- **`tomg-group-umd/huginn-0125`** (~7 GB `bf16` weights + custom Raven modeling code) -> `kill_tests/assets/huginn-0125`
- **Multi-Solution Countdown dataset** (`24,000` train / `256` val / `512` test, exact canonical expression-tree verifier) -> `kill_tests/assets/countdown_multi.json`
- **4×4 Tactical Hex dataset** (`12,000` train `4..6`-ply / `600` ID test / `400` OOD `7..8`-ply deep test, with single-refutation traps tagged) -> `kill_tests/assets/hex4_tactics.json`

*(Note: `open_spiel` is **not** required—Path 2 ships exact zero-dependency CFR+, Best-Response, and Nash Exploitability solvers in `kill_tests/path2_games/efg_games.py`.)*

---

## 2. Running the Two Parallel Jobs (2× A100-80GB Each)

### Job 1 — Path 1: Recurrent-Depth LLM Latent Branching
- **Command:** `bash kill_tests/run_path1.sh`
- **Estimated Runtime (2× A100-80GB):** **~1.5 – 2.2 hours total** *(recommended SLURM walltime: `03:30:00` or `04:00:00`)*
  - **Step 1A (`huginn_probe.py`, ~15–20 min):** Probes `tomg-group-umd/huginn-0125` (3.5B) across `K=16` random initial latent states `s_0` at depths `t in [1, 2, 4, 8, 16, 32]` (`sigma in [1, 2, 4]`), measuring latent cosine contraction, logit JSD, and `Pass@16` / `DistinctValid@16` vs. fixed-`s_0` token temperature (`temp = 0.6, 0.8, 1.0`).
  - **Step 1B (`train_causal_looped.py`, ~25–35 min × 3 arms = ~1.3–1.8 hours):** Trains an ~85M Huginn-style causal recurrent-depth transformer (`Prelude -> 4-layer Shared Core looped T=12 -> Coda`) under realistic single-witness supervision (`M_stored = 1`) across `ce_standard`, `latent_bestofk`, and `latent_repulsive_bok`, then prints an automatic **GO / KILL** comparison against `ce_standard` + token temperature (`temp = 0.5..1.1`).

### Job 2 — Path 2: Saddle-Point / Minimax Game Reasoners
- **Command:** `bash kill_tests/run_path2.sh`
- **Estimated Runtime (2× A100-80GB, running 2A on GPU 0 and 2B on GPU 1 concurrently):** **~35 – 55 minutes total** *(recommended SLURM walltime: `02:00:00`)*
  - **GPU 0 — Step 2A (`imperfect_info_nash.py`, ~30–45 min):** Evaluates `TRM`, `EBR` (`arXiv:2611.08977`), `GRAM`, `Naive GDA`, and `Extragradient Coupled Saddle` (`saddle_eg`) across `kuhn_poker` (12 infosets), `leduc_poker` (288 infosets), and `imp_goofspiel_4` (1,638 infosets) over 3 seeds in **both** sampled pure-action imitation and zero-label differentiable game-tree self-play, reporting **Support Validity (%)** and **Exact Nash Exploitability (↓)**.
  - **GPU 1 — Step 2B (`minimax_tactics.py`, ~35–50 min):** Evaluates `FeedForward` (8-layer unlooped), `TRM` (2-layer looped), `EBR` (`SXM` energy descent), and `Coupled Minimax` (`saddle_minimax`) on Tactical Hex (2 seeds), reporting **Win-Move Accuracy**, **Single-Refutation Trap Accuracy**, and **OOD Deeper-Ply Scaling (`T = 2..20` loops)**.

---

## 3. Decision Rules

- **Path 1 GO condition:** In `path1_huginn_probe.json` + the Step 1B summary table, `latent_bestofk` or `latent_repulsive_bok` at `temp = 0` beats `ce_standard`'s best token-temperature setting by **>= +2.0 pts `Pass@16`** or **>= +0.25 `DistinctCanonical@16`** at matched loop depth. Otherwise, token-level softmax sampling already subsumes continuous latent branching -> **Kill Path 1**.
- **Path 2 GO condition:**
  1. In `path2a_nash_exploitability.json`, `TRM` and single-scalar `EBR` remain heavily exploitable while `saddle_eg` cuts exact Nash exploitability substantially without losing support validity (and avoids `gda_naive`'s rotational oscillation).
  2. In `path2b_minimax_tactics.json`, `saddle_minimax` beats `feedforward`, `trm_looped`, and `ebr_sxm` on **Single-Refutation Trap Accuracy** and improves monotonically from `T = 4 -> 20` on OOD deeper-ply boards.
