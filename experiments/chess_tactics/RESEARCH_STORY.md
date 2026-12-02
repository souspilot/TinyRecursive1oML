# Beyond Energy Minimization: Step-Aligned Recurrence Induces Latent Limit-Cycle World Models

*Pilot Research Story — Prepared for Faculty Feedback*

---

## Part I: Motivation & Research Idea

### 1. Motivation: Responding to CRAM & EBR (Nov 2026)
Two prominent November 2026 papers—**CRAM** (*Classical Energies Learn to Reason 1,000× Faster than Looped Models*, [arXiv:2611.17309](https://arxiv.org/abs/2611.17309)) and **EBR** (*Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model*, [arXiv:2611.08977](https://arxiv.org/abs/2611.08977))—challenge general neural recurrence. On static constraint-satisfaction puzzles (Sudoku, Mazes, N-Queens), they show that weight-tied looped models largely perform slow descent on a single scalar energy toward a **fixed point** ($Z_t \to Z^*$), so replacing unconstrained recurrence with explicit scalar energy descent ($Z_t = Z_{t-1} - \alpha \nabla_Z E(Z_{t-1}, x)$) is dramatically more efficient.

This raises a fundamental question: **is there a computational regime where unconstrained neural recurrence strictly transcends single-energy minimization?**

Dynamically, gradient descent on a scalar energy $E(Z)$ is **conservative**: $E(Z)$ decreases monotonically toward fixed points and cannot sustain limit cycles. Yet adversarial multi-step planning (two-player games, alternating-turn tactics) is inherently **non-conservative**: the system must oscillate between opposing agents (MAX $\to$ MIN $\to$ MAX) while sequentially updating a changing world state.

### 2. Core Hypothesis & Setup
- **Looped (Weight-Tied) Transformer:** Applies one shared 4-layer block $f_\theta$ repeatedly to a latent state, $Z_t = f_\theta(Z_{t-1}, E(x))$.
- **Step-Aligned Principal Variation (PV) Supervision:** In chess, a **ply** is one half-move (White's move = ply 1, Black's reply = ply 2, etc.), and the **PV** is the optimal alternating move sequence. Rather than supervising only the root move—which traps $f_\theta$ in a fixed-point attractor—we supervise a shared move head on $Z_t$ to predict ply $m_t$ for $t \le 5$.
- **Strict Out-of-Distribution (OOD) Horizon Test:** Models are trained *only* on short Lichess tactical puzzles ($\le 5$ plies: `mateIn1`–`mateIn3`) and tested zero-shot on deeper unseen horizons (`mateIn4` = 7 plies; `mateIn5+` = 9+ plies).
- **Zero-Confounder Controls:** Across identical 600k Lichess data and 2 seeds each, we compare **energy-descent baselines** from `wwillchen/ebr` (`ebr_4l_root` and steelman `ebr_4l_pv` given our exact PV loss), **untied Transformers** (`unlooped_12l`, `unlooped_12l_pv`, final-layer `unlooped_12l_pv_final`, and 36M 20-layer `unlooped_20l_pv` matching 4 layers/ply), **root-only looped baselines** (`looped_4l_width`), and our step-aligned looped model with **no turn embedding and no loop counter** (`looped_4l_pv_noturn`).

### 3. Main Story (High-Level Takeaways)
1. **Unconstrained Step-Aligned Recurrence Beats Both Energy Descent and Deeper Untied Models (Table 1A):** Conservative energy descent (`ebr_4l_root`, and even steelman `ebr_4l_pv` given identical PV supervision) lags far behind general recurrence—even at matched training loss. Combining **weight tying + step-aligned PV supervision** (`looped_4l_pv_noturn`) achieves the highest full multi-move checkmate solve rate on unseen `OOD-Mate4` (74.5%) and `OOD-Mate5+` (39.7%) while cutting illegal moves 4×–19×, outperforming even a 36M 20-layer untied PV Transformer at 4.7× fewer parameters (7.6M).
2. **Zero-Shot Extrapolation Past Training Depth (Table 1B):** Running extra loops at test time ($t = 6, 7, 8$) recovers unseen future opponent and solver moves far above chance (>200× at ply 7), whereas untied models terminate at ply 5 and `ebr_4l_pv` collapses on unseen Black plies (`p6`, `p8`).
3. **Fixed-Point Collapse in EBR vs. Causally Active Period-2 Limit Cycle in Looped Transformers (Tables 2A–2B):** On unseen loops $t = 6, 7, 8$, both root-only `looped_4l_width` and PV-supervised `ebr_4l_pv` collapse to fixed points (`ebr_4l_pv` freezes permanently on White, scoring ~2% on Black plies `t = 6, 8`). In contrast, `looped_4l_pv_noturn`—with **zero turn embedding**—spontaneously learns a self-sustaining **period-2 turn oscillator** generalizing up to 100% zero-shot on $t = 6, 7, 8$. Shifting $Z_t$ along this **single 1D direction** *before* $f_\theta$ causally flips the moved piece color (up to 93%–99.8%) and **phase-resets the oscillator** on the next unperturbed step.
4. **A Coordinate-Aligned Recurrent World State (Tables 3A–3B):** Using an Othello-GPT–style linear square probe evaluated strictly on **Changed Squares** (where echoing the initial board scores 0%), `looped_4l_pv_noturn` strongly outperforms `looped_4l_width` and `unlooped_12l_pv`—even when `unlooped_12l_pv` is given separate per-layer probes. Weight tying keeps future board updates aligned in a single coordinate basis and extends zero-shot to unseen $t = 7$.

---

## Part II: Consolidated Results

### Table 1A: Core OOD Planning (Energy Descent vs. Untied Depth vs. Looped Recurrence)
*Full multi-move checkmate solve rate against Stockfish/Lichess replies ($N = 2000$/split, all 2-seed averages).*

| Model | Update Type | PV Loss? | `OOD-Mate4` Full | `OOD-Mate5+` Full | Illegal % |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ebr_4l_root` (7.4M, published EBR) | Energy descent ($-\alpha\nabla E$) | No | 35.5% | 11.8% | 4.67% |
| `ebr_4l_pv` (7.5M, steelman EBR) | Energy descent ($-\alpha\nabla E$) | Yes | 49.8% | 21.0% | 2.38% |
| `unlooped_12l` (21.4M, $d$=384) | Untied depth (12L) | No | 63.5% | 30.9% | 0.78% |
| `unlooped_12l_pv` (21.9M, $d$=384) | Untied depth (12L) | Yes | 68.7% | 35.2% | 0.75% |
| `unlooped_20l_pv` (36.0M, 4L/ply) | Untied depth (20L) | Yes | 70.0% | 35.8% | 0.62% |
| `looped_4l_width` (21.4M, $d$=640) | General recurrence ($f_\theta$) | No | 67.1% | 33.7% | 0.68% |
| **`looped_4l_pv_noturn` (7.6M, $d$=384)** | **General recurrence ($f_\theta$)** | **Yes** | **72.8%** | **39.7%** | **0.25%** |
| **`looped_4l_pv_noturn` (21.5M, $d$=640)** | **General recurrence ($f_\theta$)** | **Yes** | **74.5%** | **39.6%** | **0.15%** |

*\*Additional controls (2-seed averages; full tables available): putting all 5 PV heads at Layer 12 (`unlooped_12l_pv_final`, 21.9M) is worse than progressive tapping (67.0% Mate4 Full, 33.4% Mate5+ Full, 0.90% illegal); matched-width 7.5M `looped_4l_width` (65.8% Mate4 Full) and explicit turn embeddings (`looped_4l_ply`, `looped_4l_turn_only`) perform equal or worse; at exact matched FLOPs ($T=3$), `looped_4l_pv_noturn` still leads on single-move `OOD-Mate4` (`84.4%` at 21.5M / `83.5%` at 7.6M vs `81.2%` for `unlooped_12l_pv`, `82.0%` for 36M `unlooped_20l_pv`, and `71.7%` for `ebr_4l_pv`).*

---

### Table 1B: Zero-Shot Rollout Beyond Training Depth (`OOD-Mate5+`)
*Top-1 / Top-3 exact-move accuracy from the initial board alone (trained only on `p1`–`p5`; random chance $\approx 0.024\%$).\* *

| Model | `p1` (seen) | `p3` (seen) | `p5` (seen) | **`p6` (0-shot, B)** | **`p7` (0-shot, W)** | **`p8` (0-shot, B)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unlooped_20l_pv` (36.0M) | 61.9 / 88.6% | 29.4 / 49.5% | 14.5 / 25.6% | *N/A* | *N/A* | *N/A* |
| `ebr_4l_pv` (7.5M, $-\alpha\nabla E$) | 20.3 / 37.5% | 23.9 / 43.3% | 11.2 / 23.0% | **0.1 / 0.6%** *(stuck W!)* | 6.3 / 15.0% | **0.2 / 0.5%** *(stuck W!)* |
| **`looped_4l_pv_noturn` (7.6M)** | **70.4 / 91.4%** | **40.8 / 62.7%** | **19.1 / 34.5%** | **3.9 / 11.0%** | **6.1 / 14.6%** | **4.1 / 8.1%** |
| **`looped_4l_pv_noturn` (21.5M)** | **73.2 / 92.1%** | **41.3 / 62.0%** | **20.9 / 35.9%** | **3.5 / 10.1%** | **6.0 / 15.3%** | **2.5 / 6.8%** |

---

### Table 2A: Fixed-Point Collapse (EBR & Root-Looped) vs. Emergent Period-2 Limit Cycle
*Linear turn-clock probe fitted on $Z_1 \dots Z_5$ (`t % 2`: White $<0$ vs. Black $>0$) and tested zero-shot on unseen loops $t = 6, 7, 8$. No model has a turn embedding or loop counter.*

| Model | `t=1..5` (seen) | **`t=6` (0-shot, B)** | **`t=7` (0-shot, W)** | **`t=8` (0-shot, B)** | Dynamics at $t > 5$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `looped_4l_width` (7.5M, no PV) | 60.4% | 44.0% (`-0.1`) | 55.8% (`-0.1`) | 44.2% (`-0.1`) | Fixed point (chance) |
| `ebr_4l_pv` (7.5M, $-\alpha\nabla E$ + PV) | 100.0% | **2.0%** (`-1.8`) | 97.4% (`-1.6`) | **2.2%** (`-1.6`) | **Fixed-point collapse (stuck White!)** |
| **`looped_4l_pv_noturn` (7.6M, $f_\theta$ + PV)** | **100.0%** | **99.8%** (`+3.4`) | **99.8%** (`-3.1`) | **98.2%** (`+2.7`) | **Self-sustaining period-2 limit cycle** |
| **`looped_4l_pv_noturn` (21.5M, $f_\theta$ + PV)** | **100.0%** | **100.0%** (`+4.0`) | **99.6%** (`-3.0`) | **99.6%** (`+3.3`) | **Self-sustaining period-2 limit cycle** |

---

### Table 2B: Pre-Step 1D Causal Turn Steering & Oscillator Phase-Reset
*Adding $\pm \alpha u$ (1D probe vector) to $Z_t$ **before** $f_\theta$ (`looped_4l_pv_noturn`, 7.6M), then running two unperturbed steps $Z_{t+1}, Z_{t+2}$. Reports moved piece color at $Z_{t+1}$ and turn-clock state (`% White`) at $Z_{t+1} \to Z_{t+2}$.\* *

| Intervention | Baseline ($\alpha = 0$) | Steered ($\alpha = 8$) |
| :--- | :---: | :---: |
| `z1 -> z2` (normally Black $\to$ force White) | 0.0% W / 100.0% B (`clk`: 0% $\to$ 100% W) | **93.0% W** / 4.6% B (`clk`: **100% $\to$ 0.0% W**) |
| `z2 -> z3` (normally White $\to$ force Black) | 70.2% W / 5.8% B (`clk`: 100% $\to$ 0% W) | 0.0% W / **99.8% B** (`clk`: **0% $\to$ 100% W**) |

*\*Replicates on the 21.5M model (68.0% W and 94.2% B flips; 100% oscillator phase-reset on `clk2`). Post-`_step` steering barely moves predictions ($\le 2\%$), confirming the clock is read causally inside $f_\theta$.*

---

### Table 3A: Future Latent Board State — Fair Per-Ply Probe Control
*Changed-Square accuracy (`board_t[sq] != board_0[sq]`; copying `board_0` = 0%) using a **separate** linear probe per ply $t = 1 \dots 5$ so untied layers are not penalized for basis drift.*

| Model | `t=1` | `t=2` | `t=3` | `t=4` | `t=5` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unlooped_12l_pv` (21.9M) | 25.9% | 26.4% | 31.0% | 32.6% | 36.5% |
| `looped_4l_width` (7.5M, no PV) | 32.3% | 24.3% | 26.9% | 29.5% | 32.0% |
| **`looped_4l_pv_noturn` (21.5M)** | **40.7%** | **46.2%** | **45.8%** | **42.6%** | **40.1%** |

---

### Table 3B: Basis Alignment & Zero-Shot Extrapolation (Shared Probe)
*Comparing a **single shared** square probe across $t = 1 \dots 5$ against Table 3A's per-ply probe (drop at `t=1` measures cross-depth basis drift), plus zero-shot `t=7` changed-square accuracy.\* *

| Model | Shared `t=1` ($\Delta$ vs. Per-Ply) | Shared `t=2` | Shared `t=3` | **`t=7` (0-shot)** |
| :--- | :---: | :---: | :---: | :---: |
| `unlooped_12l_pv` (21.9M) | 14.3% (**-11.6% drift**) | 21.9% | 28.2% | *N/A* |
| `looped_4l_width` (7.5M, no PV) | 37.0% (+4.7%) | 28.8% | 25.4% | 19.7% |
| **`looped_4l_pv_noturn` (21.5M)** | **37.1%** (-3.6%) | **45.8%** | **45.7%** | **27.1%** |

*\*The 7.6M `looped_4l_pv_noturn` shows the same basis alignment and zero-shot `t=7` generalization (27.3%).*

---

## Part III: Open Questions for Discussion
1. **Remaining Full-Paper Controls & Test-Time Scaling:** For a full submission, we would add an explicit autoregressive token-CoT baseline (generating `p1..p5` as output tokens) and investigate why root-move accuracy plateaus across $T = 3$–$16$ (e.g., whether backward value-backup or latent tree branching unlocks monotonic test-time scaling on `mateIn5+`).
2. **Venue & Timeline (Timeliness vs. Breadth):** Given that CRAM and EBR landed in November 2026, does a strictly time-boxed post-ICML push (e.g., arXiv + ICLR workshop or TMLR, potentially with a second non-conservative game like Othello or Connect-4) make sense to lock in priority without distracting from the primary ICML submission?
3. **Follow-Up Pathway to Autonomous Scientific Discovery:** Rather than shoehorning a new domain into this first paper, does the same non-conservative $\min\text{–}\max$ recurrent inductive bias provide a clean thesis follow-up on **adversarial falsification / counterexample-guided discovery** ($\min_{\text{design}}\max_{\text{failure}}$) or **saddle-point / transition-state search** on physical energy landscapes ($\min_{x_\perp}\max_{x_\parallel} E(x)$)?
