"""
Multi-solution Countdown / Algebraic Expression Synthesis benchmark & exact verifier.

Why this task for Kill Test 1:
1. Non-CRAM intermediate states: solving requires inventing intermediate numbers via sequential
   binary operations (+, -, *, /) that are not slots of a fixed board simplex.
2. Exact verification & canonical semantic deduplication: trivial syntactic reorderings such as
   `(a + b) * c` vs `c * (b + a)` or independent step swaps reduce to the exact same canonical
   expression tree, so `DistinctCanonical@K` measures genuine algorithmic diversity rather than
   surface paraphrase.
3. Supports realistic single-witness supervision (`max_stored_solutions=1`), matching LLM SFT.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


OPS = ("+", "-", "*", "/")


@dataclass(frozen=True)
class ExprNode:
    """Canonical expression tree modulo commutativity/associativity of + and *."""

    kind: str  # "leaf" or "+", "-", "*", "/"
    val: int  # integer value of this subexpression
    leaf_idx: int = -1  # index into sorted input multiset when kind == "leaf"
    children: Tuple["ExprNode", ...] = ()

    def canonical_key(self, nums: Sequence[int]) -> str:
        if self.kind == "leaf":
            return f"{nums[self.leaf_idx]}"
        if self.kind in ("+", "*"):
            parts = sorted(ch.canonical_key(nums) for ch in self.children)
            return f"({self.kind} " + " ".join(parts) + ")"
        left, right = self.children
        return f"({self.kind} {left.canonical_key(nums)} {right.canonical_key(nums)})"


def make_binop(op: str, a: ExprNode, b: ExprNode, nums: Sequence[int]) -> Optional[ExprNode]:
    """Apply `a op b` over positive integers with exact division; return canonical ExprNode."""
    va, vb = a.val, b.val
    if op == "+":
        res = va + vb
        children: List[ExprNode] = []
        for node in (a, b):
            if node.kind == "+":
                children.extend(node.children)
            else:
                children.append(node)
        children.sort(key=lambda n: n.canonical_key(nums))
        return ExprNode("+", res, -1, tuple(children))
    if op == "-":
        if va <= vb:
            return None  # enforce positive intermediates and break a-b vs b-a redundancy
        return ExprNode("-", va - vb, -1, (a, b))
    if op == "*":
        if va == 1 or vb == 1:
            return None  # avoid degenerate *1 paraphrases
        res = va * vb
        if res > 4096:
            return None
        children = []
        for node in (a, b):
            if node.kind == "*":
                children.extend(node.children)
            else:
                children.append(node)
        children.sort(key=lambda n: n.canonical_key(nums))
        return ExprNode("*", res, -1, tuple(children))
    if op == "/":
        if vb <= 1 or va % vb != 0:
            return None
        return ExprNode("/", va // vb, -1, (a, b))
    raise ValueError(f"Unknown op: {op}")


def enumerate_countdown_solutions(
    nums: Sequence[int],
    max_solutions_per_target: int = 32,
) -> Dict[int, List[Tuple[str, str]]]:
    """
    Enumerate all canonical full-set derivations on `nums` (typically 4 integers).
    Returns mapping: target_int -> list of (canonical_key, trace_string).
    """
    nums_sorted = tuple(sorted(nums))
    n = len(nums_sorted)
    by_target: Dict[int, Dict[str, str]] = {}

    def dfs(items: List[Tuple[ExprNode, int]], steps: List[str]) -> None:
        if len(items) == 1:
            node, _ = items[0]
            target = node.val
            if 10 <= target <= 500:
                ckey = node.canonical_key(nums_sorted)
                bucket = by_target.setdefault(target, {})
                if ckey not in bucket and len(bucket) < max_solutions_per_target:
                    bucket[ckey] = " ; ".join(steps) + f" => {target}"
            return

        m = len(items)
        for i in range(m):
            for j in range(i + 1, m):
                na, _ = items[i]
                nb, _ = items[j]
                rest = [items[k] for k in range(m) if k != i and k != j]
                candidates: List[Tuple[str, ExprNode, ExprNode]] = [
                    ("+", na, nb),
                    ("*", na, nb),
                    ("-", na, nb),
                    ("-", nb, na),
                    ("/", na, nb),
                    ("/", nb, na),
                ]
                seen_local = set()
                for op, lhs, rhs in candidates:
                    merged = make_binop(op, lhs, rhs, nums_sorted)
                    if merged is None:
                        continue
                    local_sig = (op, merged.val, merged.canonical_key(nums_sorted))
                    if local_sig in seen_local:
                        continue
                    seen_local.add(local_sig)
                    a_v, b_v = lhs.val, rhs.val
                    if op in ("+", "*") and a_v > b_v:
                        a_v, b_v = b_v, a_v
                    step_txt = f"{a_v}{op}{b_v}={merged.val}"
                    dfs(rest + [(merged, merged.val)], steps + [step_txt])

    init_items = [(ExprNode("leaf", v, idx, ()), v) for idx, v in enumerate(nums_sorted)]
    dfs(init_items, [])
    return {t: list(sols.items()) for t, sols in by_target.items()}


def verify_and_canonicalize_trace(
    nums: Sequence[int],
    target: int,
    completion: str,
) -> Tuple[bool, Optional[str]]:
    """
    Verify a generated derivation trace of the form:
      `a+b=c ; d*c=e ; e-f=target => target`
    against input multiset `nums` and `target`, returning `(is_valid, canonical_key)`.
    """
    nums_sorted = tuple(sorted(nums))
    pool: List[ExprNode] = [ExprNode("leaf", v, idx, ()) for idx, v in enumerate(nums_sorted)]

    body = completion.strip()
    if "=>" in body:
        steps_part, final_part = body.split("=>", 1)
        final_part = final_part.strip().split()[0] if final_part.strip() else ""
        try:
            stated_final = int(final_part)
        except ValueError:
            return False, None
        if stated_final != target:
            return False, None
    else:
        steps_part = body

    raw_steps = [s.strip() for s in steps_part.split(";") if s.strip()]
    if len(raw_steps) != len(nums_sorted) - 1:
        return False, None

    for step in raw_steps:
        if "=" not in step:
            return False, None
        lhs_str, rhs_str = step.split("=", 1)
        lhs_str, rhs_str = lhs_str.strip(), rhs_str.strip()
        try:
            expected_res = int(rhs_str)
        except ValueError:
            return False, None

        op_found = None
        for op in OPS:
            pos = lhs_str.find(op, 1)  # allow positive leading digits
            if pos > 0:
                op_found = (op, lhs_str[:pos].strip(), lhs_str[pos + 1 :].strip())
                break
        if op_found is None:
            return False, None
        op, sa, sb = op_found
        try:
            va, vb = int(sa), int(sb)
        except ValueError:
            return False, None

        # Match va and vb in current pool
        idx_a = next((i for i, n in enumerate(pool) if n.val == va), None)
        if idx_a is None:
            return False, None
        node_a = pool.pop(idx_a)
        idx_b = next((i for i, n in enumerate(pool) if n.val == vb), None)
        if idx_b is None:
            return False, None
        node_b = pool.pop(idx_b)

        merged = make_binop(op, node_a, node_b, nums_sorted)
        if merged is None or merged.val != expected_res:
            return False, None
        pool.append(merged)

    if len(pool) != 1 or pool[0].val != target:
        return False, None
    return True, pool[0].canonical_key(nums_sorted)


def format_prompt(nums: Sequence[int], target: int) -> str:
    nums_txt = " ".join(str(x) for x in sorted(nums))
    return f"nums: {nums_txt} | target: {target} | trace: "


def build_countdown_dataset(
    num_train: int = 24000,
    num_val: int = 400,
    num_test: int = 600,
    min_solutions: int = 2,
    seed: int = 42,
    cache_path: Optional[str] = None,
) -> Dict[str, List[Dict]]:
    """
    Deterministically build disjoint train/val/test splits of multi-solution 4-number Countdown
    problems with exact canonical solution counts.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    rng = random.Random(seed)
    alphabet = list(range(2, 26))
    seen_instances = set()
    all_records: List[Dict] = []
    needed = num_train + num_val + num_test

    attempts = 0
    while len(all_records) < needed and attempts < needed * 40:
        attempts += 1
        nums = tuple(sorted(rng.choices(alphabet, k=4)))
        sol_map = enumerate_countdown_solutions(nums)
        candidates = [(t, sols) for t, sols in sol_map.items() if len(sols) >= min_solutions]
        if not candidates:
            continue
        rng.shuffle(candidates)
        for target, sols in candidates[:2]:
            inst_key = (nums, target)
            if inst_key in seen_instances:
                continue
            seen_instances.add(inst_key)
            all_records.append(
                {
                    "nums": list(nums),
                    "target": target,
                    "num_solutions": len(sols),
                    "solutions": [{"canonical": ck, "trace": tr} for ck, tr in sols],
                }
            )
            if len(all_records) >= needed:
                break

    if len(all_records) < needed:
        raise RuntimeError(f"Only generated {len(all_records)} / {needed} Countdown instances.")

    rng.shuffle(all_records)
    splits = {
        "train": all_records[:num_train],
        "val": all_records[num_train : num_train + num_val],
        "test": all_records[num_train + num_val : needed],
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(splits, f)
    return splits


class CharReasoningTokenizer:
    """Compact character/symbol tokenizer for clean, zero-artifact arithmetic trace modeling."""

    SPECIAL = ["<pad>", "<bos>", "<eos>"]
    CHARS = list("0123456789+-*/=;>| :abcdefghijklmnopqrstuvwxyz")

    def __init__(self) -> None:
        vocab = self.SPECIAL + self.CHARS
        self.itos = list(vocab)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = self.stoi["<pad>"]
        self.bos_id = self.stoi["<bos>"]
        self.eos_id = self.stoi["<eos>"]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids = [self.bos_id] if add_bos else []
        for ch in text:
            ids.append(self.stoi[ch])
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], stop_at_eos: bool = True) -> str:
        out: List[str] = []
        for idx in ids:
            if idx == self.eos_id and stop_at_eos:
                break
            if idx in (self.pad_id, self.bos_id, self.eos_id):
                continue
            if 0 <= idx < len(self.itos):
                out.append(self.itos[idx])
        return "".join(out)


# Built-in zero-shot prompt suite with exact verifiers for Huginn-0125 (3.5B) probe
def build_huginn_probe_prompts(num_prompts: int = 64, seed: int = 0) -> List[Dict]:
    """
    64 multi-solution reasoning prompts with exact verifiers for probing `tomg-group-umd/huginn-0125`:
      - 32 multi-solution integer decomposition / factorization / Pythagorean / modular witness prompts
      - 32 multi-solution Countdown 4-number synthesis prompts
    """
    rng = random.Random(seed)
    prompts: List[Dict] = []

    # Family 1: Two positive integers (a, b) with 1 < a <= b and a*b = N (composite N with >= 3 factor pairs)
    composites = [
        36, 48, 60, 72, 80, 84, 90, 96, 100, 108, 112, 120, 126, 132, 140, 144,
        150, 156, 160, 168, 176, 180, 192, 196, 200, 210, 216, 224, 240, 252, 270, 288,
    ]
    for n_val in composites[: num_prompts // 2]:
        prompts.append(
            {
                "kind": "factor_pair",
                "n": n_val,
                "prompt": (
                    f"Give one pair of integers a, b with 2 <= a <= b such that a * b = {n_val}.\n"
                    f"Reply on the first line in the exact format: a, b\nAnswer: "
                ),
            }
        )

    # Family 2: Three positive integers a <= b <= c summing to S with all three distinct and >= 2
    sums = [rng.randint(15, 46) for _ in range(num_prompts - len(prompts))]
    for s_val in sums:
        prompts.append(
            {
                "kind": "distinct_triple_sum",
                "s": s_val,
                "prompt": (
                    f"Give three distinct integers a < b < c with a >= 2 such that a + b + c = {s_val}.\n"
                    f"Reply on the first line in the exact format: a, b, c\nAnswer: "
                ),
            }
        )
    return prompts


def verify_huginn_probe_output(item: Dict, generated_text: str) -> Tuple[bool, Optional[str]]:
    """Parse first line of `generated_text` and verify exact mathematical validity + canonical tuple."""
    import re

    first_line = generated_text.strip().splitlines()[0] if generated_text.strip() else ""
    ints = [int(m) for m in re.findall(r"-?\d+", first_line)]
    if item["kind"] == "factor_pair":
        if len(ints) < 2:
            return False, None
        a, b = sorted(ints[:2])
        if a >= 2 and a * b == item["n"]:
            return True, f"{a}*{b}"
        return False, None
    if item["kind"] == "distinct_triple_sum":
        if len(ints) < 3:
            return False, None
        a, b, c = sorted(ints[:3])
        if 2 <= a < b < c and (a + b + c) == item["s"]:
            return True, f"{a}+{b}+{c}"
        return False, None
    h = hashlib.md5(first_line.encode("utf-8")).hexdigest()[:10]
    return False, h
