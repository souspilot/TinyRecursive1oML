#!/usr/bin/env python3
"""
Kill Test 1A: Zero-shot Path-Independence & Latent Contraction Probe on `tomg-group-umd/huginn-0125`.

Tests two concrete questions on the pretrained 3.5B recurrent-depth LLM:
  1. Contraction speed: Across K=16 random initial latent states s_0 ~ N(0, (sigma_mult * std)^2 I),
     how fast do pairwise latent cosine similarity -> 1.0 and next-token JSD -> 0.0 as recurrent
     depth t increases across t in [1, 2, 4, 8, 16, 32]?
  2. Latent branching vs. token temperature: On 64 multi-solution math prompts with exact verifiers,
     does greedy decoding (temp=0) from K=16 random s_0 seeds produce any non-trivial diversity
     (`DistinctValid@16`), and how does it compare against fixed-s_0 token sampling (`temp=0.6, 0.8, 1.0`)?

Supports single-GPU (`python ...`) or multi-GPU (`torchrun --nproc-per-node 2 ...`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tasks import build_huginn_probe_prompts, verify_huginn_probe_output


def init_dist() -> Tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        return rank, world_size, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, device


def make_initial_latent(
    model: Any,
    input_ids: torch.Tensor,
    sigma_mult: float,
    seed: int,
) -> Optional[Any]:
    """
    Construct a distinct random initial latent state s_0 for Raven/Huginn (`raven_modeling_minimal.py`),
    scaling its variance by `sigma_mult`. Falls back safely if custom method signatures differ.
    """
    # Locate token embedding layer defensively (Raven may expose transformer.wte or get_input_embeddings)
    embeds: Optional[torch.Tensor] = None
    try:
        emb_fn = model.get_input_embeddings()
        if emb_fn is not None:
            embeds = emb_fn(input_ids)
    except Exception:
        embeds = None
    if embeds is None:
        tr = getattr(model, "transformer", None)
        if tr is not None and hasattr(tr, "wte"):
            embeds = tr.wte(input_ids)
    if embeds is None:
        return None

    for owner in (model, getattr(model, "transformer", None), getattr(model, "model", None)):
        if owner is not None and hasattr(owner, "initialize_state"):
            init_fn = getattr(owner, "initialize_state")
            sig = inspect.signature(init_fn)
            kwargs: Dict[str, Any] = {}
            if "scale" in sig.parameters:
                kwargs["scale"] = float(sigma_mult)
            torch.manual_seed(seed)
            if input_ids.is_cuda:
                torch.cuda.manual_seed(seed)
            try:
                state = init_fn(embeds, **kwargs)
            except Exception:
                try:
                    state = init_fn(embeds)
                except Exception:
                    return None
            if "scale" not in sig.parameters and sigma_mult != 1.0:
                if torch.is_tensor(state):
                    state = state * float(sigma_mult)
                elif isinstance(state, (tuple, list)):
                    state = type(state)(s * float(sigma_mult) if torch.is_tensor(s) else s for s in state)
            return state
    return None


@torch.no_grad()
def forward_huginn_with_latent(
    model: Any,
    input_ids: torch.Tensor,
    num_steps: int,
    sigma_mult: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run one forward pass at recurrent depth `num_steps` with random latent seed `seed`,
    returning `(last_token_logits [B, V], last_token_latent [B, D])`.
    """
    sig = inspect.signature(model.forward)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}

    if "num_steps" in params:
        kwargs["num_steps"] = int(num_steps)

    init_state = make_initial_latent(model, input_ids, sigma_mult=sigma_mult, seed=seed)
    if init_state is not None and "input_states" in params:
        kwargs["input_states"] = init_state
    else:
        torch.manual_seed(seed)
        if input_ids.is_cuda:
            torch.cuda.manual_seed(seed)

    if "output_details" in params:
        kwargs["output_details"] = {
            "return_logits": True,
            "return_latents": True,
            "return_head": False,
            "return_attention": False,
            "return_stats": False,
        }
    elif "output_hidden_states" in params:
        kwargs["output_hidden_states"] = True

    out = model(input_ids=input_ids, **kwargs)
    logits = out.logits[:, -1, :].float()

    latent_vec: Optional[torch.Tensor] = None
    for attr in ("latent_states", "latents", "last_hidden_state", "hidden_states"):
        val = getattr(out, attr, None)
        if val is not None:
            if torch.is_tensor(val):
                latent_vec = val[:, -1, :].float() if val.ndim == 3 else val[-1, :, -1, :].float()
                break
            if isinstance(val, (tuple, list)) and len(val) > 0 and torch.is_tensor(val[-1]):
                t_last = val[-1]
                latent_vec = t_last[:, -1, :].float() if t_last.ndim == 3 else t_last.float()
                break

    if latent_vec is None:
        # Fallback: use top-2048 centered logit vector as representation proxy
        latent_vec = logits[:, : min(2048, logits.shape[-1])] - logits[:, : min(2048, logits.shape[-1])].mean(
            dim=-1, keepdim=True
        )
    return logits, latent_vec


def pairwise_cos_and_jsd(
    latents: torch.Tensor,  # [K, D]
    logits: torch.Tensor,  # [K, V]
) -> Tuple[float, float, float]:
    """Compute mean off-diagonal cosine similarity, mean pairwise JSD (nats), and top-1 agreement."""
    k = latents.shape[0]
    normed = F.normalize(latents, dim=-1)
    sim = normed @ normed.T
    mask = ~torch.eye(k, dtype=torch.bool, device=latents.device)
    mean_cos = sim[mask].mean().item()

    probs = F.softmax(logits, dim=-1).clamp_min(1e-12)
    log_probs = probs.log()
    # Pairwise JSD across K distributions
    jsd_vals: List[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            m = 0.5 * (probs[i] + probs[j])
            log_m = m.log()
            kl_i = (probs[i] * (log_probs[i] - log_m)).sum()
            kl_j = (probs[j] * (log_probs[j] - log_m)).sum()
            jsd_vals.append(0.5 * (kl_i + kl_j).item())
    mean_jsd = sum(jsd_vals) / max(len(jsd_vals), 1)

    top1 = logits.argmax(dim=-1)
    top1_agree = (top1.unsqueeze(0) == top1.unsqueeze(1))[mask].float().mean().item()
    return mean_cos, mean_jsd, top1_agree


@torch.no_grad()
def generate_completion(
    model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,  # [1, L]
    max_new_tokens: int,
    num_steps: int,
    temperature: float,
    latent_seed_base: int,
    vary_latent: bool,
    sigma_mult: float = 1.0,
) -> str:
    cur = prompt_ids.clone()
    eos_id = tokenizer.eos_token_id
    for step_idx in range(max_new_tokens):
        l_seed = (latent_seed_base * 1009 + step_idx) if vary_latent else 12345
        logits, _ = forward_huginn_with_latent(
            model, cur, num_steps=num_steps, sigma_mult=sigma_mult, seed=l_seed
        )
        if temperature <= 0.0:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        else:
            gen = torch.Generator(device=logits.device)
            gen.manual_seed(latent_seed_base * 7919 + step_idx)
            probs = F.softmax(logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1, generator=gen)
        cur = torch.cat([cur, next_tok], dim=1)
        if eos_id is not None and next_tok.item() == eos_id:
            break
        decoded_tail = tokenizer.decode(cur[0, prompt_ids.shape[1] :], skip_special_tokens=True)
        if "\n" in decoded_tail.lstrip():
            break
    return tokenizer.decode(cur[0, prompt_ids.shape[1] :], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot Huginn-0125 path-independence probe")
    parser.add_argument("--model_path", type=str, default="kill_tests/assets/huginn-0125")
    parser.add_argument("--hf_repo", type=str, default="tomg-group-umd/huginn-0125")
    parser.add_argument("--num_prompts", type=int, default=64)
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--sigma_mults", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--gen_depth", type=int, default=24)
    parser.add_argument("--max_new_tokens", type=int, default=20)
    parser.add_argument("--out_json", type=str, default="kill_tests/results/path1_huginn_probe.json")
    args = parser.parse_args()

    rank, world_size, device = init_dist()
    t0 = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

    # Compatibility shim: transformers >=5.0 expects `_tied_weights_keys` to be a dict, whereas
    # Huginn-0125's 2025 `raven_modeling_minimal.py` defines it as a list (e.g. ["lm_head.weight"]).
    if hasattr(PreTrainedModel, "get_expanded_tied_weights_keys"):
        _orig_get_tied = PreTrainedModel.get_expanded_tied_weights_keys

        def _compat_get_tied(self: Any, *f_args: Any, **f_kwargs: Any) -> Any:
            tk = getattr(self, "_tied_weights_keys", None)
            if isinstance(tk, (list, tuple)):
                self._tied_weights_keys = {k: "transformer.wte.weight" for k in tk}
            return _orig_get_tied(self, *f_args, **f_kwargs)

        PreTrainedModel.get_expanded_tied_weights_keys = _compat_get_tied  # type: ignore[method-assign]

    load_source = args.model_path if os.path.isdir(args.model_path) else args.hf_repo
    local_only = os.path.isdir(args.model_path)
    if rank == 0:
        print(f"[Huginn Probe] Loading {load_source} (local_only={local_only}) on {world_size} GPU(s)...")

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(load_source, trust_remote_code=True, local_files_only=local_only)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            load_source,
            dtype=dtype,
            trust_remote_code=True,
            local_files_only=local_only,
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            load_source,
            torch_dtype=dtype,
            trust_remote_code=True,
            local_files_only=local_only,
        ).to(device)
    model.eval()

    prompts = build_huginn_probe_prompts(num_prompts=args.num_prompts, seed=0)
    my_indices = list(range(rank, len(prompts), world_size))

    # Part 1: Contraction curve across recurrent depth t and initial scale sigma_mult
    contraction_accum: Dict[str, List[Tuple[float, float, float]]] = {}
    for sigma in args.sigma_mults:
        for depth in args.depths:
            contraction_accum[f"s{sigma}_d{depth}"] = []

    # Probe contraction on first 32 prompts (sharded)
    probe_indices = [i for i in my_indices if i < min(32, len(prompts))]
    for idx in probe_indices:
        p_ids = tokenizer.encode(prompts[idx]["prompt"], return_tensors="pt").to(device)
        for sigma in args.sigma_mults:
            for depth in args.depths:
                lat_list, log_list = [], []
                for k in range(args.num_samples):
                    logits, lat = forward_huginn_with_latent(
                        model, p_ids, num_steps=depth, sigma_mult=sigma, seed=1000 * idx + k + 1
                    )
                    lat_list.append(lat.squeeze(0))
                    log_list.append(logits.squeeze(0))
                cos_v, jsd_v, agree_v = pairwise_cos_and_jsd(torch.stack(lat_list), torch.stack(log_list))
                contraction_accum[f"s{sigma}_d{depth}"].append((cos_v, jsd_v, agree_v))

    # Part 2: Generation validity & distinct@16 — Pure Latent Branching vs. Token Temperature
    modes = [
        ("latent_s1.0_temp0", True, 1.0, 0.0),
        ("latent_s2.0_temp0", True, 2.0, 0.0),
        ("latent_s4.0_temp0", True, 4.0, 0.0),
        ("fixed_s0_temp0.6", False, 1.0, 0.6),
        ("fixed_s0_temp0.8", False, 1.0, 0.8),
        ("fixed_s0_temp1.0", False, 1.0, 1.0),
    ]
    gen_accum: Dict[str, List[Tuple[float, float, float, float]]] = {m[0]: [] for m in modes}

    for idx in my_indices:
        item = prompts[idx]
        p_ids = tokenizer.encode(item["prompt"], return_tensors="pt").to(device)
        for m_name, vary_lat, sigma, temp in modes:
            valid_flags: List[bool] = []
            canon_set = set()
            raw_set = set()
            for k in range(args.num_samples):
                txt = generate_completion(
                    model,
                    tokenizer,
                    p_ids,
                    max_new_tokens=args.max_new_tokens,
                    num_steps=args.gen_depth,
                    temperature=temp,
                    latent_seed_base=5000 * idx + k + 1,
                    vary_latent=vary_lat,
                    sigma_mult=sigma,
                )
                raw_set.add(txt.strip())
                ok, ckey = verify_huginn_probe_output(item, txt)
                valid_flags.append(ok)
                if ok and ckey is not None:
                    canon_set.add(ckey)
            pass1 = sum(valid_flags) / len(valid_flags)
            pass_k = 1.0 if any(valid_flags) else 0.0
            gen_accum[m_name].append((pass1, pass_k, float(len(canon_set)), float(len(raw_set))))

    # Gather across ranks
    payload = {"contraction": contraction_accum, "generation": gen_accum}
    if world_size > 1:
        gathered: List[Optional[Dict[str, Any]]] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]

    if rank == 0:
        summary_contraction: Dict[str, Dict[str, float]] = {}
        for key in contraction_accum:
            rows = [r for g in gathered if g is not None for r in g["contraction"][key]]
            n = max(len(rows), 1)
            summary_contraction[key] = {
                "mean_latent_cos": sum(r[0] for r in rows) / n,
                "mean_logit_jsd_nats": sum(r[1] for r in rows) / n,
                "top1_token_agreement": sum(r[2] for r in rows) / n,
            }

        summary_gen: Dict[str, Dict[str, float]] = {}
        for m_name, _, _, _ in modes:
            rows = [r for g in gathered if g is not None for r in g["generation"][m_name]]
            n = max(len(rows), 1)
            summary_gen[m_name] = {
                "validity_pass1": sum(r[0] for r in rows) / n,
                f"pass@{args.num_samples}": sum(r[1] for r in rows) / n,
                f"distinct_valid@{args.num_samples}": sum(r[2] for r in rows) / n,
                f"distinct_raw@{args.num_samples}": sum(r[3] for r in rows) / n,
            }

        elapsed_min = (time.time() - t0) / 60.0
        result = {
            "model": load_source,
            "num_prompts": len(prompts),
            "num_samples": args.num_samples,
            "elapsed_minutes": round(elapsed_min, 2),
            "contraction": summary_contraction,
            "generation": summary_gen,
        }
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print("\n=== Huginn-0125 Path-Independence Contraction Table ===")
        print(f"{'Setting':<16} {'Latent CosSim':>15} {'Logit JSD (nats)':>18} {'Top-1 Agree':>14}")
        for key, vals in summary_contraction.items():
            print(
                f"{key:<16} {vals['mean_latent_cos']:>15.4f} "
                f"{vals['mean_logit_jsd_nats']:>18.5f} {vals['top1_token_agreement']:>14.4f}"
            )

        print(f"\n=== Huginn-0125 Generation (K={args.num_samples}, depth={args.gen_depth}) ===")
        print(f"{'Mode':<20} {'Pass@1':>10} {f'Pass@{args.num_samples}':>10} {'DistinctValid':>15} {'DistinctRaw':>13}")
        for m_name, vals in summary_gen.items():
            print(
                f"{m_name:<20} {vals['validity_pass1']:>10.3f} "
                f"{vals[f'pass@{args.num_samples}']:>10.3f} "
                f"{vals[f'distinct_valid@{args.num_samples}']:>15.2f} "
                f"{vals[f'distinct_raw@{args.num_samples}']:>13.2f}"
            )
        print(f"\nSaved Huginn probe results to {args.out_json} ({elapsed_min:.1f} min)")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
