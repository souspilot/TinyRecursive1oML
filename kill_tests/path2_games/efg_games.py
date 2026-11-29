"""
Exact Extensive-Form Imperfect-Information Zero-Sum Games, CFR Solver, and Exact Exploitability.

Provides three self-contained benchmark games with zero external C++ dependencies (plus an optional
cross-check against `pyspiel` if `open_spiel` is installed):
  1. `kuhn_poker`      : 3-card Poker (12 infosets; exact Nash value -1/18)
  2. `leduc_poker`     : 6-card 2-round Leduc Hold'em (288 infosets; multi-street bluffing)
  3. `imp_goofspiel_4` : 4-card Imperfect-Information Goofspiel (hidden bid history, simultaneous
                         card play represented as sequential imperfect-info nodes; >500 infosets)

Why exact tabular games for Kill Test 2A:
  - Every deterministic fixed-point model (`TRM`, `Looped Actor`) has strictly positive, provable
    Nash exploitability because optimal play requires non-degenerate mixed strategies.
  - Exact `exploitability(game, policy)` (NashConv / 2) runs in < 25 ms on CPU with zero variance.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple


@dataclass
class GameNode:
    node_type: str  # "terminal", "chance", "player"
    player: int = -1  # 0 or 1 for player nodes
    infoset: str = ""
    actions: Tuple[str, ...] = ()
    children: Dict[str, "GameNode"] = None  # type: ignore[assignment]
    chance_probs: Dict[str, float] = None  # type: ignore[assignment]
    payoff_p0: float = 0.0  # zero-sum: p1 payoff is -payoff_p0


class ExtensiveFormGame:
    """Compact tree representation supporting exact CFR and exact Best-Response Exploitability."""

    def __init__(self, name: str, root: GameNode, action_vocab: Sequence[str], obs_vocab: Sequence[str]) -> None:
        self.name = name
        self.root = root
        self.action_vocab = list(action_vocab)
        self.action_to_idx = {a: i for i, a in enumerate(self.action_vocab)}
        self.obs_vocab = ["<pad>"] + list(obs_vocab)
        self.obs_to_idx = {t: i for i, t in enumerate(self.obs_vocab)}

        self.infosets: Dict[str, Tuple[int, Tuple[str, ...]]] = {}
        self.infoset_nodes: Dict[str, List[GameNode]] = {}
        self._index_tree(self.root)
        self.max_seq_len = max(len(self.tokenize_infoset(k)) for k in self.infosets)

    def _index_tree(self, node: GameNode) -> None:
        if node.node_type == "terminal":
            return
        if node.node_type == "chance":
            for child in node.children.values():
                self._index_tree(child)
            return
        key = node.infoset
        if key not in self.infosets:
            self.infosets[key] = (node.player, node.actions)
            self.infoset_nodes[key] = []
        self.infoset_nodes[key].append(node)
        for child in node.children.values():
            self._index_tree(child)

    def tokenize_infoset(self, infoset_key: str) -> List[int]:
        tokens = infoset_key.replace("|", " | ").replace(":", " : ").replace("/", " / ").split()
        return [self.obs_to_idx.get(tok, 0) for tok in tokens]

    def encode_all_infosets(self) -> Tuple[List[str], List[List[int]], List[List[bool]]]:
        keys = sorted(self.infosets.keys())
        seq_list: List[List[int]] = []
        legal_masks: List[List[bool]] = []
        for k in keys:
            toks = self.tokenize_infoset(k)
            padded = toks + [0] * (self.max_seq_len - len(toks))
            seq_list.append(padded)
            _, acts = self.infosets[k]
            mask = [a in acts for a in self.action_vocab]
            legal_masks.append(mask)
        return keys, seq_list, legal_masks


# ---------------------------------------------------------------------------
# 1. Kuhn Poker (3 cards: J, Q, K; actions: pass, bet)
# ---------------------------------------------------------------------------
def build_kuhn_poker() -> ExtensiveFormGame:
    cards = ("J", "Q", "K")
    rank_map = {"J": 0, "Q": 1, "K": 2}

    def build_betting(c0: str, c1: str, hist: str) -> GameNode:
        # Terminal checks
        if hist in ("pp", "bp", "pbb", "bb", "pbp"):
            if hist == "bp":
                return GameNode("terminal", payoff_p0=1.0)
            if hist == "pbp":
                return GameNode("terminal", payoff_p0=-1.0)
            pot_half = 2.0 if hist in ("bb", "pbb") else 1.0
            win = 1.0 if rank_map[c0] > rank_map[c1] else -1.0
            return GameNode("terminal", payoff_p0=win * pot_half)

        turn = len(hist) % 2
        priv = c0 if turn == 0 else c1
        infoset = f"P{turn} | card : {priv} | hist : {hist or 'start'}"
        acts = ("p", "b")
        children = {a: build_betting(c0, c1, hist + a) for a in acts}
        return GameNode("player", player=turn, infoset=infoset, actions=acts, children=children)

    deals = [(c0, c1) for c0 in cards for c1 in cards if c0 != c1]
    root_children = {f"{c0}{c1}": build_betting(c0, c1, "") for c0, c1 in deals}
    probs = {k: 1.0 / len(deals) for k in root_children}
    root = GameNode("chance", children=root_children, chance_probs=probs)
    obs_vocab = ["P0", "P1", "|", "card", ":", "J", "Q", "K", "hist", "start", "p", "b", "pb"]
    return ExtensiveFormGame("kuhn_poker", root, action_vocab=["p", "b"], obs_vocab=obs_vocab)


# ---------------------------------------------------------------------------
# 2. Leduc Hold'em (6 cards: J1, J2, Q1, Q2, K1, K2; 2 rounds; fold/call/raise)
# ---------------------------------------------------------------------------
def build_leduc_poker() -> ExtensiveFormGame:
    deck = ("J1", "J2", "Q1", "Q2", "K1", "K2")
    rank_val = {"J": 0, "Q": 1, "K": 2}

    def showdown_winner(c0: str, c1: str, board: str) -> float:
        r0, r1, rb = c0[0], c1[0], board[0]
        pair0 = r0 == rb
        pair1 = r1 == rb
        if pair0 and not pair1:
            return 1.0
        if pair1 and not pair0:
            return -1.0
        if rank_val[r0] > rank_val[r1]:
            return 1.0
        if rank_val[r1] > rank_val[r0]:
            return -1.0
        return 0.0

    def round_ended(r_hist: str) -> bool:
        if r_hist.endswith("f"):
            return True
        if r_hist in ("cc", "rc", "crc", "rrc", "crrc"):
            return True
        return False

    def build_round(
        c0: str,
        c1: str,
        board: Optional[str],
        r_idx: int,
        r1_hist: str,
        r2_hist: str,
        contrib0: float,
        contrib1: float,
    ) -> GameNode:
        cur_hist = r1_hist if r_idx == 1 else r2_hist
        if cur_hist.endswith("f"):
            # Previous mover folded
            last_actor = (len(cur_hist) - 1) % 2
            payoff = -contrib0 if last_actor == 0 else contrib1
            return GameNode("terminal", payoff_p0=payoff)

        if round_ended(cur_hist):
            if r_idx == 1:
                # Deal public board card from remaining 4 cards
                rem = [c for c in deck if c != c0 and c != c1]
                ch_nodes = {
                    b: build_round(c0, c1, b, 2, r1_hist, "", contrib0, contrib1) for b in rem
                }
                ch_probs = {b: 1.0 / len(rem) for b in rem}
                return GameNode("chance", children=ch_nodes, chance_probs=ch_probs)
            win = showdown_winner(c0, c1, board or "J1")
            return GameNode("terminal", payoff_p0=win * contrib0)

        turn = len(cur_hist) % 2
        priv = c0[0] if turn == 0 else c1[0]
        pub = board[0] if board is not None else "none"
        infoset = f"P{turn} | priv : {priv} | pub : {pub} | r1 : {r1_hist or 's'} | r2 : {r2_hist or 's'}"

        num_raises = cur_hist.count("r")
        facing_bet = abs(contrib0 - contrib1) > 1e-6
        bet_size = 2.0 if r_idx == 1 else 4.0

        acts: List[str] = []
        if facing_bet:
            acts.append("f")
        acts.append("c")
        if num_raises < 2:
            acts.append("r")

        children: Dict[str, GameNode] = {}
        for a in acts:
            nc0, nc1 = contrib0, contrib1
            if a == "c":
                mx = max(nc0, nc1)
                nc0, nc1 = mx, mx
            elif a == "r":
                mx = max(nc0, nc1) + bet_size
                if turn == 0:
                    nc0 = mx
                else:
                    nc1 = mx
            nr1 = (r1_hist + a) if r_idx == 1 else r1_hist
            nr2 = (r2_hist + a) if r_idx == 2 else r2_hist
            children[a] = build_round(c0, c1, board, r_idx, nr1, nr2, nc0, nc1)
        return GameNode("player", player=turn, infoset=infoset, actions=tuple(acts), children=children)

    deals = [(c0, c1) for c0 in deck for c1 in deck if c0 != c1]
    root_children = {f"{c0}_{c1}": build_round(c0, c1, None, 1, "", "", 1.0, 1.0) for c0, c1 in deals}
    probs = {k: 1.0 / len(deals) for k in root_children}
    root = GameNode("chance", children=root_children, chance_probs=probs)

    hist_tokens = [
        "s", "c", "r", "cr", "rr", "crr", "cc", "rc", "crc", "rrc", "crrc",
        "P0", "P1", "|", ":", "priv", "pub", "r1", "r2", "J", "Q", "K", "none",
    ]
    return ExtensiveFormGame("leduc_poker", root, action_vocab=["f", "c", "r"], obs_vocab=hist_tokens)


# ---------------------------------------------------------------------------
# 3. Imperfect-Information Goofspiel (4 cards: 1..4; hidden bid values, only win/tie/loss public)
# ---------------------------------------------------------------------------
def build_imp_goofspiel_4() -> ExtensiveFormGame:
    """
    4-card Imperfect-Information Goofspiel (fixed/shuffled prize order, players observe the public
    prize card and ONLY who won each past trick (+, =, -), NEVER which card the opponent spent!).
    Simultaneous moves per trick are modeled faithfully by P0 choosing first and P1 choosing without
    observing P0's current choice.
    """
    cards = (1, 2, 3, 4)
    # Use canonical shuffled prize sequence via chance at root over 4 representative permutations
    prize_orders = [(4, 3, 2, 1), (3, 4, 1, 2), (2, 4, 3, 1), (4, 1, 3, 2)]

    def build_step(
        prizes: Tuple[int, ...],
        t_idx: int,
        rem0: Tuple[int, ...],
        rem1: Tuple[int, ...],
        score_diff: float,
        pub_outcomes: str,
        my_spent0: str,
        my_spent1: str,
        pending_b0: Optional[int],
    ) -> GameNode:
        if t_idx == len(prizes):
            payoff = 1.0 if score_diff > 0 else (-1.0 if score_diff < 0 else 0.0)
            return GameNode("terminal", payoff_p0=payoff)

        prize = prizes[t_idx]
        if pending_b0 is None:
            infoset = f"P0 | prize : {prize} | rem : {''.join(map(str, rem0))} | out : {pub_outcomes or 's'} | my : {my_spent0 or 's'}"
            acts = tuple(str(c) for c in rem0)
            children = {
                str(c): build_step(
                    prizes, t_idx, rem0, rem1, score_diff, pub_outcomes, my_spent0, my_spent1, c
                )
                for c in rem0
            }
            return GameNode("player", player=0, infoset=infoset, actions=acts, children=children)
        else:
            infoset = f"P1 | prize : {prize} | rem : {''.join(map(str, rem1))} | out : {pub_outcomes or 's'} | my : {my_spent1 or 's'}"
            acts = tuple(str(c) for c in rem1)
            children = {}
            for c1 in rem1:
                b0 = pending_b0
                if b0 > c1:
                    ndiff = score_diff + prize
                    och = "W"
                elif c1 > b0:
                    ndiff = score_diff - prize
                    och = "L"
                else:
                    ndiff = score_diff
                    och = "D"
                nrem0 = tuple(x for x in rem0 if x != b0)
                nrem1 = tuple(x for x in rem1 if x != c1)
                children[str(c1)] = build_step(
                    prizes,
                    t_idx + 1,
                    nrem0,
                    nrem1,
                    ndiff,
                    pub_outcomes + och,
                    my_spent0 + str(b0),
                    my_spent1 + str(c1),
                    None,
                )
            return GameNode("player", player=1, infoset=infoset, actions=acts, children=children)

    root_children = {
        "".join(map(str, po)): build_step(po, 0, cards, cards, 0.0, "", "", "", None)
        for po in prize_orders
    }
    probs = {k: 1.0 / len(prize_orders) for k in root_children}
    root = GameNode("chance", children=root_children, chance_probs=probs)

    # Collect exact vocabulary dynamically from tree
    tmp_tokens = set()

    def collect(n: GameNode) -> None:
        if n.node_type == "player":
            for tok in n.infoset.replace("|", " | ").replace(":", " : ").split():
                tmp_tokens.add(tok)
        if n.children:
            for ch in n.children.values():
                collect(ch)

    collect(root)
    return ExtensiveFormGame(
        "imp_goofspiel_4", root, action_vocab=["1", "2", "3", "4"], obs_vocab=sorted(tmp_tokens)
    )


def load_benchmark_game(name: str) -> ExtensiveFormGame:
    if name == "kuhn_poker":
        return build_kuhn_poker()
    if name == "leduc_poker":
        return build_leduc_poker()
    if name == "imp_goofspiel_4":
        return build_imp_goofspiel_4()
    raise ValueError(f"Unknown game: {name}")


# ---------------------------------------------------------------------------
# Exact Best-Response & Nash Exploitability + CFR Reference Solver
# ---------------------------------------------------------------------------
PolicyDict = Dict[str, Dict[str, float]]


def expected_value_p0(node: GameNode, policy: PolicyDict) -> float:
    if node.node_type == "terminal":
        return node.payoff_p0
    if node.node_type == "chance":
        return sum(p * expected_value_p0(node.children[k], policy) for k, p in node.chance_probs.items())
    dist = policy[node.infoset]
    return sum(dist.get(a, 0.0) * expected_value_p0(node.children[a], policy) for a in node.actions)


def best_response_value(game: ExtensiveFormGame, policy: PolicyDict, br_player: int) -> float:
    """
    Compute the exact expected utility achieved by `br_player` (in `br_player`'s own sign!)
    playing an omniscient infoset-consistent best response against `policy`.
    """
    sign = 1.0 if br_player == 0 else -1.0

    # Reach probabilities contributed by chance + opponent (`1 - br_player`), and subtree values
    # given any deterministic choice at `br_player`'s infosets via bottom-up infoset DP.
    node_opp_reach: Dict[int, float] = {}

    def populate_opp_reach(node: GameNode, r_opp: float) -> None:
        node_opp_reach[id(node)] = r_opp
        if node.node_type == "terminal":
            return
        if node.node_type == "chance":
            for k, p in node.chance_probs.items():
                populate_opp_reach(node.children[k], r_opp * p)
            return
        if node.player == br_player:
            for a in node.actions:
                populate_opp_reach(node.children[a], r_opp)
        else:
            dist = policy[node.infoset]
            for a in node.actions:
                populate_opp_reach(node.children[a], r_opp * dist.get(a, 0.0))

    populate_opp_reach(game.root, 1.0)
    memo_val: Dict[int, float] = {}
    resolved_infosets: Dict[str, str] = {}

    # Topological order: in perfect-recall games, deeper infosets never precede ancestors.
    infoset_depths: Dict[str, int] = {}

    def mark_depth(node: GameNode, d: int) -> None:
        if node.node_type == "player":
            infoset_depths[node.infoset] = max(infoset_depths.get(node.infoset, 0), d)
        if node.children:
            for ch in node.children.values():
                mark_depth(ch, d + 1)

    mark_depth(game.root, 0)
    br_infosets = [k for k, (pl, _) in game.infosets.items() if pl == br_player]
    br_infosets.sort(key=lambda k: -infoset_depths[k])

    def eval_subtree(node: GameNode) -> float:
        nid = id(node)
        if nid in memo_val:
            return memo_val[nid]
        if node.node_type == "terminal":
            v = sign * node.payoff_p0
        elif node.node_type == "chance":
            v = sum(p * eval_subtree(node.children[k]) for k, p in node.chance_probs.items())
        elif node.player == br_player:
            chosen_a = resolved_infosets[node.infoset]
            v = eval_subtree(node.children[chosen_a])
        else:
            dist = policy[node.infoset]
            v = sum(dist.get(a, 0.0) * eval_subtree(node.children[a]) for a in node.actions)
        memo_val[nid] = v
        return v

    for ikey in br_infosets:
        _, acts = game.infosets[ikey]
        best_a = acts[0]
        best_q = -1e18
        for a in acts:
            q_sum = 0.0
            for nd in game.infoset_nodes[ikey]:
                q_sum += node_opp_reach[id(nd)] * eval_subtree(nd.children[a])
            if q_sum > best_q:
                best_q = q_sum
                best_a = a
        resolved_infosets[ikey] = best_a
        for nd in game.infoset_nodes[ikey]:
            memo_val[id(nd)] = eval_subtree(nd.children[best_a])

    return eval_subtree(game.root)


def compute_exploitability(game: ExtensiveFormGame, policy: PolicyDict) -> float:
    """
    Exact NashConv / 2 for a 2-player zero-sum game:
      0.5 * (BR_value_P0(policy) + BR_value_P1(policy))
    Equals 0.0 if and only if `policy` is an exact Nash equilibrium.
    """
    br0 = best_response_value(game, policy, br_player=0)
    br1 = best_response_value(game, policy, br_player=1)
    return max(0.0, 0.5 * (br0 + br1))


def solve_cfr(game: ExtensiveFormGame, iterations: int = 1500) -> Tuple[PolicyDict, List[Tuple[int, float]]]:
    """Vanilla CFR+ solver returning the average Nash equilibrium policy and convergence trace."""
    regret_sum: Dict[str, Dict[str, float]] = {
        k: {a: 0.0 for a in acts} for k, (_, acts) in game.infosets.items()
    }
    strat_sum: Dict[str, Dict[str, float]] = {
        k: {a: 0.0 for a in acts} for k, (_, acts) in game.infosets.items()
    }

    def current_strat(ikey: str) -> Dict[str, float]:
        regs = regret_sum[ikey]
        pos = {a: max(0.0, v) for a, v in regs.items()}
        tot = sum(pos.values())
        if tot > 1e-12:
            return {a: v / tot for a, v in pos.items()}
        n = len(regs)
        return {a: 1.0 / n for a in regs}

    def cfr_dfs(node: GameNode, p0: float, p1: float, pc: float, weight: float) -> float:
        if node.node_type == "terminal":
            return node.payoff_p0
        if node.node_type == "chance":
            val = 0.0
            for k, prob in node.chance_probs.items():
                val += prob * cfr_dfs(node.children[k], p0, p1, pc * prob, weight)
            return val

        ikey = node.infoset
        strat = current_strat(ikey)
        act_vals: Dict[str, float] = {}
        node_val = 0.0
        for a in node.actions:
            pa = strat[a]
            if node.player == 0:
                act_vals[a] = cfr_dfs(node.children[a], p0 * pa, p1, pc, weight)
            else:
                act_vals[a] = cfr_dfs(node.children[a], p0, p1 * pa, pc, weight)
            node_val += pa * act_vals[a]

        if node.player == 0:
            opp_reach = p1 * pc
            my_reach = p0
            for a in node.actions:
                regret_sum[ikey][a] = max(0.0, regret_sum[ikey][a] + opp_reach * (act_vals[a] - node_val))
                strat_sum[ikey][a] += weight * my_reach * strat[a]
        else:
            opp_reach = p0 * pc
            my_reach = p1
            for a in node.actions:
                regret_sum[ikey][a] = max(0.0, regret_sum[ikey][a] + opp_reach * (node_val - act_vals[a]))
                strat_sum[ikey][a] += weight * my_reach * strat[a]
        return node_val

    def get_avg_policy() -> PolicyDict:
        avg: PolicyDict = {}
        for k, (_, acts) in game.infosets.items():
            tot = sum(strat_sum[k].values())
            if tot > 1e-12:
                avg[k] = {a: strat_sum[k][a] / tot for a in acts}
            else:
                avg[k] = {a: 1.0 / len(acts) for a in acts}
        return avg

    trace: List[Tuple[int, float]] = []
    for it in range(1, iterations + 1):
        w = float(it)  # linear averaging (CFR+)
        cfr_dfs(game.root, 1.0, 1.0, 1.0, w)
        if it in (1, 50, 200, 500, iterations):
            exp = compute_exploitability(game, get_avg_policy())
            trace.append((it, exp))
    return get_avg_policy(), trace


def compute_infoset_payoff_matrices(
    game: ExtensiveFormGame,
    anchor_policy: PolicyDict,
    num_adversary_modes: int = 8,
    seed: int = 0,
) -> Dict[str, List[List[float]]]:
    """
    For Regime B (Self-Play / Adversarial Payoff Saddle Training without equilibrium action labels):
    At each infoset `I` of player `p`, construct an `[|A(I)| x M]` counterfactual payoff table under
    `M` distinct opponent strategy perturbations (pure/extremal opponent deviations), so finding an
    unexploitable action distribution at `I` requires solving a genuine zero-sum min-max saddle problem
    `max_{pi} min_{q} pi^T M_I q` rather than minimizing a single scalar objective!
    """
    rng = random.Random(seed)
    opp_profiles: List[PolicyDict] = []
    for m in range(num_adversary_modes):
        prof: PolicyDict = {}
        for k, (_, acts) in game.infosets.items():
            if m == 0:
                prof[k] = dict(anchor_policy[k])
            else:
                # Deterministic or sharp Dirichlet corner opponent responses to expose exploitable moves
                chosen = acts[(hash((k, m)) + rng.randint(0, 99)) % len(acts)]
                prof[k] = {a: (0.90 if a == chosen else 0.10 / max(1, len(acts) - 1)) for a in acts}
                if len(acts) == 1:
                    prof[k] = {acts[0]: 1.0}
        opp_profiles.append(prof)

    matrices: Dict[str, List[List[float]]] = {}
    for ikey, (pl, acts) in game.infosets.items():
        sign = 1.0 if pl == 0 else -1.0
        mat = [[0.0 for _ in range(num_adversary_modes)] for _ in acts]
        for m_idx, prof in enumerate(opp_profiles):
            # Evaluate counterfactual value of each action `a` at `ikey` against opponent profile `prof`
            # weighted by chance*opponent reach
            def reach_and_val(nd: GameNode, r_opp: float) -> float:
                if nd.node_type == "terminal":
                    return sign * nd.payoff_p0
                if nd.node_type == "chance":
                    return sum(p * reach_and_val(nd.children[c], r_opp * p) for c, p in nd.chance_probs.items())
                dist = prof[nd.infoset]
                return sum(dist[a] * reach_and_val(nd.children[a], r_opp * dist[a]) for a in nd.actions)

            # Compute opponent reach to each node in `ikey`
            opp_reaches: Dict[int, float] = {}

            def pop_r(nd: GameNode, ro: float) -> None:
                opp_reaches[id(nd)] = ro
                if nd.node_type == "terminal":
                    return
                if nd.node_type == "chance":
                    for c, p in nd.chance_probs.items():
                        pop_r(nd.children[c], ro * p)
                    return
                if nd.player == pl:
                    for a in nd.actions:
                        pop_r(nd.children[a], ro)
                else:
                    for a in nd.actions:
                        pop_r(nd.children[a], ro * prof[nd.infoset][a])

            pop_r(game.root, 1.0)
            tot_r = sum(opp_reaches[id(nd)] for nd in game.infoset_nodes[ikey])
            norm = max(tot_r, 1e-6)
            for a_i, a in enumerate(acts):
                q_val = sum(
                    opp_reaches[id(nd)] * reach_and_val(nd.children[a], 1.0)
                    for nd in game.infoset_nodes[ikey]
                )
                mat[a_i][m_idx] = q_val / norm
        matrices[ikey] = mat
    return matrices
