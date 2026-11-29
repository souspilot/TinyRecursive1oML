#!/usr/bin/env python3
"""
Kill Test 1B: ~85M Huginn-style Causal Recurrent-Depth Transformer on Multi-Solution Countdown.

Directly pits continuous latent-space branching (`Best-of-K` / repulsive SXM over random initial
states s_0 ~ N(0, I)) against the critical LLM baseline: standard single-rollout CE training
evaluated with ordinary token-level temperature sampling (`temp in [0.5, 0.7, 0.9, 1.1]`)!

Crucially, training uses ONLY ONE stored solution per prompt (`max_stored_solutions=1`), matching
realistic LLM post-training where you do not observe the full ground-truth solution set Y(x).

Architecture (~85M actual params, ~310M effective depth-unrolled params at T=12):
  - Prelude: 2 causal Transformer blocks
  - Recurrent Core: 4 shared causal Transformer blocks looped T=12 times with input adapter
    re-injection and sequence/token Gaussian latent seed s_0 ~ N(0, I)
  - Coda: 2 causal Transformer blocks + LM head

Methods (`--method`):
  1. `ce_standard`          : Huginn baseline (single rollout, truncated BPTT H=4)
  2. `latent_bestofk`       : Forward SXM / Best-of-K (K=8 latent seeds, 7 no_grad, 1 backprop H=4)
  3. `latent_repulsive_bok` : Best-of-K + pairwise latent cosine repulsion across K seeds + H=6 grad loops
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from tasks import (
    CharReasoningTokenizer,
    build_countdown_dataset,
    format_prompt,
    verify_and_canonicalize_trace,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, c))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CausalRecurrentDepthLM(nn.Module):
    """Huginn-style Prelude -> Looped Shared Core (with input re-injection + s_0) -> Coda."""

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 128,
        d_model: int = 768,
        n_heads: int = 12,
        mlp_hidden: int = 2048,
        prelude_layers: int = 2,
        core_layers: int = 4,
        coda_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        self.prelude = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(prelude_layers)]
        )
        # Adapter merges current recurrent state z_t with grounded prelude context e_x (like Huginn)
        self.adapter = nn.Linear(2 * d_model, d_model, bias=False)
        self.core = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(core_layers)]
        )
        self.core_norm = RMSNorm(d_model)
        self.coda = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_hidden) for _ in range(coda_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def encode_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for blk in self.prelude:
            x = blk(x)
        return x

    def sample_s0(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        sigma: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        # Persistent sequence-level latent vector broadcast across positions (prevents token-noise washout)
        s0_seq = torch.randn(batch_size, 1, self.d_model, device=device, dtype=dtype, generator=generator)
        s0_tok = 0.25 * torch.randn(
            batch_size, seq_len, self.d_model, device=device, dtype=dtype, generator=generator
        )
        return sigma * (s0_seq + s0_tok)

    def run_from_prelude(
        self,
        e_x: torch.Tensor,  # [B, L, D]
        s0: torch.Tensor,  # [B, L, D]
        num_loops: int = 12,
        grad_loops: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = s0
        no_grad_steps = max(0, num_loops - grad_loops)
        if no_grad_steps > 0:
            with torch.no_grad():
                for _ in range(no_grad_steps):
                    h = self.adapter(torch.cat([z, e_x], dim=-1))
                    for blk in self.core:
                        h = blk(h)
                    z = self.core_norm(h)
            # Re-inject s0 linearly when grad_loops < num_loops? Deliberately NOT here:
            # this tests true recurrent transport through the final `grad_loops` iterations!
            z = z.detach()

        for _ in range(num_loops - no_grad_steps):
            h = self.adapter(torch.cat([z, e_x], dim=-1))
            for blk in self.core:
                h = blk(h)
            z = self.core_norm(h)

        out = z
        for blk in self.coda:
            out = blk(out)
        logits = self.lm_head(self.final_norm(out))
        return logits, z

    def forward(
        self,
        input_ids: torch.Tensor,
        s0: Optional[torch.Tensor] = None,
        num_loops: int = 12,
        grad_loops: int = 4,
        sigma: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e_x = self.encode_prelude(input_ids)
        if s0 is None:
            s0 = self.sample_s0(input_ids.shape[0], input_ids.shape[1], e_x.device, e_x.dtype, sigma=sigma)
        return self.run_from_prelude(e_x, s0, num_loops=num_loops, grad_loops=grad_loops)


def build_tensor_split(
    records: List[Dict],
    tokenizer: CharReasoningTokenizer,
    max_seq_len: int = 96,
    max_stored_solutions: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pack `(prompt + trace + <eos>)` into fixed-length `input_ids` and `labels` (-100 on prompt & pad).
    Stores at most `max_stored_solutions` per input (default=1: realistic single-witness LLM SFT).
    """
    all_inp: List[List[int]] = []
    all_lbl: List[List[int]] = []
    for rec in records:
        prompt_str = format_prompt(rec["nums"], rec["target"])
        p_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
        for sol in rec["solutions"][:max_stored_solutions]:
            c_ids = tokenizer.encode(sol["trace"], add_bos=False, add_eos=True)
            full = (p_ids + c_ids)[:max_seq_len]
            # Next-token shift: input = full[:-1], target = full[1:]
            inp = full[:-1]
            lbl = ([-100] * (len(p_ids) - 1) + c_ids)[: len(inp)]
            pad_n = (max_seq_len - 1) - len(inp)
            inp = inp + [tokenizer.pad_id] * pad_n
            lbl = lbl + [-100] * pad_n
            all_inp.append(inp)
            all_lbl.append(lbl)
    return torch.tensor(all_inp, dtype=torch.long), torch.tensor(all_lbl, dtype=torch.long)


def per_sequence_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean token cross-entropy per sequence [B]."""
    b, l, v = logits.shape
    tok_loss = F.cross_entropy(logits.reshape(b * l, v), labels.reshape(b * l), ignore_index=-100, reduction="none")
    tok_loss = tok_loss.view(b, l)
    mask = (labels != -100).float()
    return (tok_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


@torch.no_grad()
def evaluate_countdown(
    raw_model: CausalRecurrentDepthLM,
    records: List[Dict],
    tokenizer: CharReasoningTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_loops: int,
    num_samples: int = 16,
    vary_latent: bool = True,
    temperature: float = 0.0,
    sigma: float = 1.0,
    max_new_tokens: int = 44,
) -> Dict[str, float]:
    """
    Evaluate `Pass@1`, `Pass@K`, `DistinctCanonical@K` (fraction of true canonical solutions covered
    and raw count), plus `LatentCosSim` across the K parallel seeds on the prompt's final token.
    """
    raw_model.eval()
    pass1_list: List[float] = []
    passk_list: List[float] = []
    distinct_list: List[float] = []
    cov_ratio_list: List[float] = []
    cos_list: List[float] = []

    batch_prompts = 32
    for start in range(0, len(records), batch_prompts):
        chunk = records[start : start + batch_prompts]
        p_toks = [tokenizer.encode(format_prompt(r["nums"], r["target"]), add_bos=True) for r in chunk]
        max_p = max(len(x) for x in p_toks)
        # Left-pad prompts? Our model uses absolute pos_emb without pad mask, so group by exact prompt length!
        by_len: Dict[int, List[int]] = {}
        for local_i, toks in enumerate(p_toks):
            by_len.setdefault(len(toks), []).append(local_i)

        for plen, idxs in by_len.items():
            sub_records = [chunk[i] for i in idxs]
            bsz = len(sub_records)
            base_ids = torch.tensor([p_toks[i] for i in idxs], dtype=torch.long, device=device)  # [B, plen]
            # Expand B prompts x K samples -> [B*K, plen]
            cur = base_ids.repeat_interleave(num_samples, dim=0)

            gen = torch.Generator(device=device)
            gen.manual_seed(9001 + start + plen)
            if vary_latent:
                s0_full = raw_model.sample_s0(
                    bsz * num_samples, plen + max_new_tokens, device, amp_dtype, sigma=sigma, generator=gen
                )
            else:
                s0_one = raw_model.sample_s0(
                    bsz, plen + max_new_tokens, device, amp_dtype, sigma=sigma, generator=gen
                )
                s0_full = s0_one.repeat_interleave(num_samples, dim=0)

            # Measure prompt-end latent cosine similarity across K trajectories
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, z_prompt = raw_model(
                    cur, s0=s0_full[:, :plen, :], num_loops=num_loops, grad_loops=0, sigma=sigma
                )
            z_end = F.normalize(z_prompt[:, -1, :].float().view(bsz, num_samples, -1), dim=-1)
            sim = torch.bmm(z_end, z_end.transpose(1, 2))  # [B, K, K]
            eye = torch.eye(num_samples, dtype=torch.bool, device=device).unsqueeze(0)
            for b_i in range(bsz):
                cos_list.append(sim[b_i][~eye[0]].mean().item())

            finished = torch.zeros(bsz * num_samples, dtype=torch.bool, device=device)
            for step in range(max_new_tokens):
                cur_len = cur.shape[1]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits, _ = raw_model(
                        cur, s0=s0_full[:, :cur_len, :], num_loops=num_loops, grad_loops=0, sigma=sigma
                    )
                next_logits = logits[:, -1, :].float()
                if temperature <= 0.0:
                    next_tok = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = F.softmax(next_logits / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1, generator=gen)
                cur = torch.cat([cur, next_tok], dim=1)
                finished |= next_tok.squeeze(-1) == tokenizer.eos_id
                if bool(finished.all()):
                    break

            gen_tokens = cur[:, plen:].cpu().tolist()
            for b_i, rec in enumerate(sub_records):
                v_cnt = 0
                found_canon = set()
                for k_i in range(num_samples):
                    seq = gen_tokens[b_i * num_samples + k_i]
                    txt = tokenizer.decode(seq, stop_at_eos=True)
                    ok, ckey = verify_and_canonicalize_trace(rec["nums"], rec["target"], txt)
                    if ok and ckey is not None:
                        v_cnt += 1
                        found_canon.add(ckey)
                pass1_list.append(v_cnt / num_samples)
                passk_list.append(1.0 if v_cnt > 0 else 0.0)
                distinct_list.append(float(len(found_canon)))
                denom = min(rec["num_solutions"], num_samples)
                cov_ratio_list.append(len(found_canon) / max(denom, 1))

    n = max(len(pass1_list), 1)
    return {
        "pass@1": sum(pass1_list) / n,
        f"pass@{num_samples}": sum(passk_list) / n,
        f"distinct_canonical@{num_samples}": sum(distinct_list) / n,
        f"coverage_ratio@{num_samples}": sum(cov_ratio_list) / n,
        "latent_cos_sim": sum(cos_list) / max(len(cos_list), 1),
    }


def summarize_directory(results_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(results_dir, "path1_looped_*.json")))
    if not files:
        print(f"No Path 1B result files found in {results_dir}")
        return

    print("\n" + "=" * 96)
    print("PATH 1B KILL TEST SUMMARY: Latent Branching vs. Standard Token Temperature (Matched Model)")
    print("=" * 96)
    header = f"{'Train Method':<22} {'Inference Mode':<22} {'Pass@1':>8} {'Pass@16':>9} {'Distinct@16':>13} {'CovRatio':>10} {'LatCos':>8}"
    print(header)
    print("-" * len(header))

    best_ce_temp_passk = 0.0
    best_ce_temp_dist = 0.0
    best_lat_passk = 0.0
    best_lat_dist = 0.0

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        m = data["method"]
        for mode_name, metrics in data["test_eval"].items():
            p1 = metrics["pass@1"]
            pk = metrics["pass@16"]
            dc = metrics["distinct_canonical@16"]
            cr = metrics["coverage_ratio@16"]
            lc = metrics["latent_cos_sim"]
            print(f"{m:<22} {mode_name:<22} {p1:>8.3f} {pk:>9.3f} {dc:>13.2f} {cr:>10.3f} {lc:>8.3f}")
            if m == "ce_standard" and "temp" in mode_name and mode_name != "latent_temp0.0":
                best_ce_temp_passk = max(best_ce_temp_passk, pk)
                best_ce_temp_dist = max(best_ce_temp_dist, dc)
            if m != "ce_standard" and mode_name == "latent_temp0.0":
                best_lat_passk = max(best_lat_passk, pk)
                best_lat_dist = max(best_lat_dist, dc)

    print("-" * len(header))
    delta_pk = best_lat_passk - best_ce_temp_passk
    delta_dc = best_lat_dist - best_ce_temp_dist
    verdict = "GO (Latent branching beats best token-temperature baseline!)" if (delta_pk >= 0.02 or delta_dc >= 0.25) else (
        "KILL / PIVOT TO PATH 2 (Token temperature matches or beats continuous latent branching)"
    )
    print(f"Best Latent-Branching (temp=0) vs. Best CE Token-Temp: dPass@16 = {delta_pk:+.3f}, dDistinct@16 = {delta_dc:+.2f}")
    print(f"VERDICT: {verdict}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kill Test 1B: Causal Looped Transformer")
    parser.add_argument(
        "--method",
        type=str,
        default="ce_standard",
        choices=["ce_standard", "latent_bestofk", "latent_repulsive_bok"],
    )
    parser.add_argument("--summarize_dir", type=str, default=None)
    parser.add_argument("--data_cache", type=str, default="kill_tests/assets/countdown_multi.json")
    parser.add_argument("--out_dir", type=str, default="kill_tests/results")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--global_batch_size", type=int, default=128)
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--num_loops", type=int, default=12)
    parser.add_argument("--grad_loops", type=int, default=4)
    parser.add_argument("--repulsion_coef", type=float, default=0.15)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--mlp_hidden", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_train", type=int, default=24000)
    parser.add_argument("--num_val", type=int, default=256)
    parser.add_argument("--num_test", type=int, default=512)
    parser.add_argument("--eval_samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.summarize_dir:
        summarize_directory(args.summarize_dir)
        return

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    if rank == 0:
        build_countdown_dataset(
            num_train=args.num_train,
            num_val=args.num_val,
            num_test=args.num_test,
            seed=args.seed,
            cache_path=args.data_cache,
        )
    if world_size > 1:
        dist.barrier()

    splits = build_countdown_dataset(
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        seed=args.seed,
        cache_path=args.data_cache,
    )
    tokenizer = CharReasoningTokenizer()
    train_inp, train_lbl = build_tensor_split(splits["train"], tokenizer, max_seq_len=96, max_stored_solutions=1)

    raw_model = CausalRecurrentDepthLM(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=128,
        d_model=args.d_model,
        n_heads=args.n_heads,
        mlp_hidden=args.mlp_hidden,
    ).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    if rank == 0:
        print(
            f"[Path 1B] Method={args.method} | Params={n_params/1e6:.1f}M | Loops={args.num_loops} "
            f"| Steps={args.steps} | WorldSize={world_size}"
        )

    model: nn.Module = DDP(raw_model, device_ids=[device.index]) if world_size > 1 else raw_model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda"

    local_bsz = max(1, args.global_batch_size // world_size)
    # Match total forward sequence evaluations? No: keep `local_bsz` prompts for CE, and for K-rollout methods
    # use `local_bsz // 2` prompts (since K-1 rollouts reuse encode_prelude in no_grad and only 1 rollout backprops!)
    if args.method != "ce_standard":
        local_bsz = max(4, local_bsz // 2)

    grad_loops = max(args.grad_loops, 6) if args.method == "latent_repulsive_bok" else args.grad_loops
    n_train = train_inp.shape[0]
    t0 = time.time()

    for step in range(1, args.steps + 1):
        model.train()
        # Cosine LR schedule with 5% warmup
        if step < int(0.05 * args.steps):
            lr_now = args.lr * (step / max(1, int(0.05 * args.steps)))
        else:
            prog = (step - 0.05 * args.steps) / max(1.0, 0.95 * args.steps)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        idx = torch.randint(0, n_train, (local_bsz,))
        x_b = train_inp[idx].to(device, non_blocking=True)
        y_b = train_lbl[idx].to(device, non_blocking=True)
        bsz, seqlen = x_b.shape

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if args.method == "ce_standard":
                logits, _ = model(x_b, num_loops=args.num_loops, grad_loops=grad_loops)
                loss = per_sequence_ce(logits.float(), y_b).mean()
            else:
                k = args.rollouts
                # Sample K candidate initial latent trajectories [K, B, L, D]
                s0_all = raw_model.sample_s0(k * bsz, seqlen, device, amp_dtype)
                with torch.no_grad():
                    e_x_ng = raw_model.encode_prelude(x_b).repeat_interleave(k, dim=0)
                    cand_logits, cand_z = raw_model.run_from_prelude(
                        e_x_ng, s0_all, num_loops=args.num_loops, grad_loops=0
                    )
                    cand_losses = per_sequence_ce(cand_logits.float(), y_b.repeat_interleave(k, dim=0)).view(bsz, k)
                    best_k = cand_losses.argmin(dim=1)  # [B]

                s0_reshaped = s0_all.view(bsz, k, seqlen, -1)
                gather_idx = best_k.view(bsz, 1, 1, 1).expand(bsz, 1, seqlen, raw_model.d_model)
                s0_win = s0_reshaped.gather(1, gather_idx).squeeze(1)

                if args.method == "latent_bestofk":
                    win_logits, _ = model(x_b, s0=s0_win, num_loops=args.num_loops, grad_loops=grad_loops)
                    loss = per_sequence_ce(win_logits.float(), y_b).mean()
                else:
                    # `latent_repulsive_bok`: also pick a second random rollout `k_alt != best_k` and push
                    # their final recurrent states apart while training `best_k` on CE!
                    offsets = torch.randint(1, k, (bsz,), device=device)
                    alt_k = (best_k + offsets) % k
                    alt_idx = alt_k.view(bsz, 1, 1, 1).expand(bsz, 1, seqlen, raw_model.d_model)
                    s0_alt = s0_reshaped.gather(1, alt_idx).squeeze(1)

                    x_pair = torch.cat([x_b, x_b], dim=0)
                    s0_pair = torch.cat([s0_win, s0_alt], dim=0)
                    pair_logits, pair_z = model(x_pair, s0=s0_pair, num_loops=args.num_loops, grad_loops=grad_loops)
                    ce_loss = per_sequence_ce(pair_logits[:bsz].float(), y_b).mean()

                    # Sequence-pooled recurrent representations on prompt/early completion positions
                    z_win = F.normalize(pair_z[:bsz].float().mean(dim=1), dim=-1)
                    z_alt = F.normalize(pair_z[bsz:].float().mean(dim=1), dim=-1)
                    # Penalize positive cosine alignment > 0.2 between distinct s_0 seeds on the SAME input
                    cos_pair = (z_win * z_alt).sum(dim=-1)
                    rep_loss = F.relu(cos_pair - 0.15).pow(2).mean()
                    loss = ce_loss + args.repulsion_coef * rep_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if rank == 0 and (step % max(1, args.steps // 10) == 0 or step == 1):
            mins = (time.time() - t0) / 60.0
            print(f"  step {step:6d}/{args.steps} | loss={loss.item():.4f} | lr={lr_now:.2e} | elapsed={mins:.1f}m")

    if world_size > 1:
        dist.barrier()

    # Final evaluation on rank 0 across both latent branching and token temperature sweeps
    if rank == 0:
        eval_modes = [
            ("latent_temp0.0", True, 0.0, 1.0),
            ("latent_s1.5_temp0.0", True, 0.0, 1.5),
            ("latent_temp0.6", True, 0.6, 1.0),
            ("fixed_temp0.5", False, 0.5, 1.0),
            ("fixed_temp0.7", False, 0.7, 1.0),
            ("fixed_temp0.9", False, 0.9, 1.0),
            ("fixed_temp1.1", False, 1.1, 1.0),
        ]
        test_results: Dict[str, Dict[str, float]] = {}
        for m_name, v_lat, temp, sig in eval_modes:
            metrics = evaluate_countdown(
                raw_model,
                splits["test"],
                tokenizer,
                device=device,
                amp_dtype=amp_dtype,
                num_loops=args.num_loops,
                num_samples=args.eval_samples,
                vary_latent=v_lat,
                temperature=temp,
                sigma=sig,
            )
            test_results[m_name] = metrics
            print(
                f"  [Eval {args.method} | {m_name:<19}] "
                f"Pass@1={metrics['pass@1']:.3f}  "
                f"Pass@{args.eval_samples}={metrics[f'pass@{args.eval_samples}']:.3f}  "
                f"Distinct@{args.eval_samples}={metrics[f'distinct_canonical@{args.eval_samples}']:.2f}  "
                f"LatCos={metrics['latent_cos_sim']:.3f}"
            )

        os.makedirs(args.out_dir, exist_ok=True)
        out_path = os.path.join(args.out_dir, f"path1_looped_{args.method}_seed{args.seed}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "method": args.method,
                    "params": n_params,
                    "steps": args.steps,
                    "num_loops": args.num_loops,
                    "grad_loops": grad_loops,
                    "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
                    "test_eval": test_results,
                },
                f,
                indent=2,
            )
        print(f"[Path 1B] Saved {out_path}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
