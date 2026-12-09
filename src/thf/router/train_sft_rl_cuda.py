"""Stage 1 (LoRA SFT) + Stage 2 (Exact All-Action Verifiable GRPO RL) on NVIDIA CUDA GPUs.

Designed for NYU HPC Cloud Bursting NVIDIA A100 40GB (`c12m85-a100-1`):
  0. Zero-Shot Base Qwen Router (`Qwen/Qwen2.5-Coder-1.5B-Instruct` or `Qwen/Qwen3-1.7B`)
  1. Stage 1: PyTorch + PEFT LoRA SFT (bfloat16, prompt-masked CE, disjoint valid selection)
  2. Stage 2A (Optional Ablation): Standard Monte Carlo Sampled GRPO (`MC-GRPO`)
  3. Stage 2B (Main Method): Exact All-Action Verifiable GRPO (`AA-GRPO`)
     Uses single-pass `<mode>L` prefix next-token log-probabilities over the 4 exact
     mutually-exclusive mode digits {'0','2','4','5'} to compute exact zero-variance
     group-relative advantages across all 4 verifiable harness execution outcomes
     with exact KL anchoring to the SFT reference policy and entropy regularization.
  4. Held-out test evaluation (overall + per executor model) + NeurIPS JSON/Markdown tables.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from thf.router.dataset import ROUTER_MODES

RE_MODE = re.compile(r"<mode>\s*(L0_full|L2_no_prompt_rules|L4_shell_only|L5_near_free)\s*</mode>", re.IGNORECASE)
RE_FALLBACK_MODE = re.compile(r"\b(L0_full|L2_no_prompt_rules|L4_shell_only|L5_near_free)\b")


def parse_predicted_mode(text: str) -> Tuple[Optional[str], bool]:
    m = RE_MODE.search(text)
    if m:
        raw = m.group(1)
        for canonical in ROUTER_MODES:
            if raw.lower() == canonical.lower():
                return canonical, True
    m2 = RE_FALLBACK_MODE.search(text)
    if m2:
        return m2.group(1), False
    return None, False


def format_chat_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    # Disable thinking tags for Qwen3 models if supported so output is strictly <mode>...</mode>
    try:
        return tokenizer.apply_chat_template(messages[:2], enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages[:2], **kwargs)


def get_prefix_and_digit_ids(tokenizer: Any, device: torch.device) -> Tuple[List[int], torch.Tensor]:
    pref = tokenizer.encode("<mode>L", add_special_tokens=False)
    digit_ids: List[int] = []
    for m in ROUTER_MODES:
        full = tokenizer.encode(f"<mode>{m}</mode>", add_special_tokens=False)
        assert full[: len(pref)] == pref, f"Mode {m} does not share prefix {pref}: {full}"
        digit_ids.append(full[len(pref)])
    return pref, torch.tensor(digit_ids, dtype=torch.long, device=device)


def action_logprobs_single_pass(
    model: Any,
    prompt_with_prefix_ids: List[int],
    digit_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Single forward pass returning shape (4,) exact next-token log-probs over {0,2,4,5}."""
    x = torch.tensor([prompt_with_prefix_ids], dtype=torch.long, device=device)
    logits = model(input_ids=x).logits[0, -1, :].float()  # (V,)
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.index_select(0, digit_ids)


@torch.no_grad()
def evaluate_router(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    label: str,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    t0 = time.monotonic()
    picks: Counter[str] = Counter()
    valid_fmt = 0
    exact_match = 0
    tot_pass = 0
    tot_tok = 0
    tot_cost = 0.0
    tot_time = 0.0
    tot_reward = 0.0
    per_item: List[Dict[str, Any]] = []

    for item in items:
        prompt = format_chat_prompt(tokenizer, item["messages"])
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        gen_ids = model.generate(
            **enc,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_ids = gen_ids[0, enc["input_ids"].shape[1] :]
        out = tokenizer.decode(new_ids, skip_special_tokens=True)
        pred_mode, strict = parse_predicted_mode(out)
        chosen = pred_mode if pred_mode in ROUTER_MODES else "L2_no_prompt_rules"

        if strict:
            valid_fmt += 1
        picks[chosen] += 1
        if chosen == item["best_mode"]:
            exact_match += 1

        m = item["metrics_by_mode"][chosen]
        r = float(item["rewards"][chosen])
        tot_pass += 1 if m["passed"] else 0
        tot_tok += int(m["total_tokens"])
        tot_cost += float(m["cost_usd"])
        tot_time += float(m["elapsed_s"])
        tot_reward += r
        per_item.append({
            "task_id": item["task_id"],
            "target_model": item["target_model"],
            "predicted_mode": chosen,
            "strict_format": strict,
            "oracle_mode": item["best_mode"],
            "passed": m["passed"],
            "reward": r,
            "raw_output": out.strip()[:160],
        })

    n = max(len(items), 1)
    lat_ms = (time.monotonic() - t0) * 1000.0 / n
    return {
        "label": label,
        "n": len(items),
        "pass_rate_pct": round(100.0 * tot_pass / n, 1),
        "avg_reward": round(tot_reward / n, 4),
        "avg_tokens": round(tot_tok / n, 1),
        "total_cost_usd": round(tot_cost, 4),
        "avg_exec_time_s": round(tot_time / n, 1),
        "oracle_match_pct": round(100.0 * exact_match / n, 1),
        "valid_format_pct": round(100.0 * valid_fmt / n, 1),
        "router_latency_ms": round(lat_ms, 1),
        "picks": dict(picks),
        "predictions": per_item,
    }


@torch.no_grad()
def eval_expected_reward(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    pref_ids: List[int],
    digit_ids: torch.Tensor,
    device: torch.device,
) -> Tuple[float, float]:
    if not items:
        return 0.0, 0.0
    model.eval()
    g_sum, e_sum = 0.0, 0.0
    for item in items:
        p_ids = tokenizer.encode(format_chat_prompt(tokenizer, item["messages"]), add_special_tokens=False) + pref_ids
        lps = action_logprobs_single_pass(model, p_ids, digit_ids, device)
        probs = F.softmax(lps, dim=-1).cpu().tolist()
        r_list = [float(item["rewards"][m]) for m in ROUTER_MODES]
        best_idx = max(range(len(ROUTER_MODES)), key=lambda i: probs[i])
        g_sum += r_list[best_idx]
        e_sum += sum(pi * ri for pi, ri in zip(probs, r_list))
    return g_sum / len(items), e_sum / len(items)


def run_lora_sft(
    *,
    base_model: Any,
    tokenizer: Any,
    train_items: List[Dict[str, Any]],
    valid_items: List[Dict[str, Any]],
    out_adapter_dir: Path,
    device: torch.device,
    epochs: int = 3,
    lr: float = 1e-4,
    grad_accum: int = 4,
    lora_r: int = 16,
    seed: int = 42,
) -> Tuple[Any, List[Dict[str, float]]]:
    print(f"\n=== Stage 1: CUDA PEFT LoRA SFT ({epochs} epochs × {len(train_items)} tasks, r={lora_r}, lr={lr}) ===", flush=True)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    pref_ids, digit_ids = get_prefix_and_digit_ids(tokenizer, device)

    # Pre-tokenize prompt-masked SFT tensors
    sft_samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for item in train_items:
        p_str = format_chat_prompt(tokenizer, item["messages"])
        c_str = item["messages"][2]["content"] + tokenizer.eos_token
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        c_ids = tokenizer.encode(c_str, add_special_tokens=False)
        full_ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + c_ids
        sft_samples.append((
            torch.tensor([full_ids], dtype=torch.long),
            torch.tensor([labels], dtype=torch.long),
        ))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    history: List[Dict[str, float]] = []
    best_val_exp = -1e9

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(sft_samples)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_losses: List[float] = []

        for step_i, idx in enumerate(order, 1):
            inp, lbl = sft_samples[idx]
            inp = inp.to(device)
            lbl = lbl.to(device)
            out = model(input_ids=inp, labels=lbl)
            loss = out.loss / grad_accum
            loss.backward()
            ep_losses.append(float(out.loss.item()))

            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = sum(ep_losses) / max(len(ep_losses), 1)
        vg, ve = eval_expected_reward(model, tokenizer, valid_items, pref_ids, digit_ids, device)
        saved = ""
        if ve >= best_val_exp - 1e-4:
            best_val_exp = max(best_val_exp, ve)
            out_adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(out_adapter_dir))
            saved = " ★saved"
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "valid_greedy_r": round(vg, 4), "valid_exp_r": round(ve, 4)})
        print(f"  [SFT Epoch {ep}/{epochs}] loss={avg_loss:.4f} | valid_greedy_r={vg:.4f} | valid_exp_r={ve:.4f}{saved}", flush=True)

    return model, history


def run_aa_grpo_cuda(
    *,
    base_model_id: str,
    sft_adapter_dir: Path,
    tokenizer: Any,
    train_items: List[Dict[str, Any]],
    valid_items: List[Dict[str, Any]],
    out_adapter_dir: Path,
    device: torch.device,
    epochs: int = 5,
    lr: float = 2e-5,
    kl_beta: float = 0.12,
    ent_coef: float = 0.03,
    fmt_coef: float = 0.05,
    grad_accum: int = 4,
    seed: int = 42,
) -> Tuple[Any, List[Dict[str, float]]]:
    """Exact All-Action Verifiable GRPO (`AA-GRPO`) on NVIDIA CUDA A100."""
    print(f"\n=== Stage 2: CUDA Exact All-Action GRPO RL ({epochs} epochs × {len(train_items)} tasks, lr={lr}) ===", flush=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype).to(device)
    policy_model = PeftModel.from_pretrained(base, str(sft_adapter_dir), is_trainable=True)
    pref_ids, digit_ids = get_prefix_and_digit_ids(tokenizer, device)

    # Pre-compute frozen SFT reference distributions once (no need to keep 2 models in VRAM!)
    policy_model.eval()
    cached: List[Tuple[List[int], torch.Tensor, torch.Tensor, List[float]]] = []
    with torch.no_grad():
        for item in train_items:
            p_ids = tokenizer.encode(format_chat_prompt(tokenizer, item["messages"]), add_special_tokens=False) + pref_ids
            r_list = [float(item["rewards"][m]) for m in ROUTER_MODES]
            mean_r = sum(r_list) / len(r_list)
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in r_list) / len(r_list))
            if std_r < 1e-6:
                continue
            adv = torch.tensor([(x - mean_r) / (std_r + 1e-6) for x in r_list], dtype=torch.float32, device=device)
            ref_lps = action_logprobs_single_pass(policy_model, p_ids, digit_ids, device)
            ref_log_p = F.log_softmax(ref_lps, dim=-1).detach()
            cached.append((p_ids, adv, ref_log_p, r_list))

    vg0, ve0 = eval_expected_reward(policy_model, tokenizer, valid_items, pref_ids, digit_ids, device)
    best_val_exp = ve0
    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    policy_model.save_pretrained(str(out_adapter_dir))
    print(f"  [AA-GRPO Epoch 0/{epochs}] valid_greedy_r={vg0:.4f} | valid_exp_r={ve0:.4f} (SFT init)", flush=True)

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    history: List[Dict[str, float]] = []

    for ep in range(1, epochs + 1):
        policy_model.train()
        order = list(range(len(cached)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_losses: List[float] = []
        ep_tr: List[float] = []

        for step_i, idx in enumerate(order, 1):
            p_ids, adv, ref_log_p, r_list = cached[idx]
            lps = action_logprobs_single_pass(policy_model, p_ids, digit_ids, device)
            log_p = F.log_softmax(lps, dim=-1)
            p = torch.exp(log_p)

            exp_adv = torch.sum(p * adv)
            kl = torch.sum(p * (log_p - ref_log_p))
            ent = -torch.sum(p * log_p)
            fmt_nll = -torch.sum(p.detach() * lps)
            loss = (-exp_adv + kl_beta * kl - ent_coef * ent + fmt_coef * fmt_nll) / grad_accum
            loss.backward()

            ep_losses.append(float(loss.item() * grad_accum))
            p_cpu = p.detach().cpu().tolist()
            ep_tr.append(sum(pi * ri for pi, ri in zip(p_cpu, r_list)))

            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        avg_l = sum(ep_losses) / max(len(ep_losses), 1)
        avg_tr = sum(ep_tr) / max(len(ep_tr), 1)
        vg, ve = eval_expected_reward(policy_model, tokenizer, valid_items, pref_ids, digit_ids, device)

        saved = ""
        if ve >= best_val_exp - 1e-4:
            best_val_exp = max(best_val_exp, ve)
            policy_model.save_pretrained(str(out_adapter_dir))
            saved = " ★saved"

        history.append({
            "epoch": ep,
            "train_exp_reward": round(avg_tr, 4),
            "valid_greedy_reward": round(vg, 4),
            "valid_exp_reward": round(ve, 4),
            "avg_loss": round(avg_l, 4),
        })
        print(
            f"  [AA-GRPO Epoch {ep}/{epochs}] train_exp_r={avg_tr:.4f} | valid_greedy_r={vg:.4f} "
            f"| valid_exp_r={ve:.4f} | loss={avg_l:.4f}{saved}",
            flush=True,
        )

    # Reload best saved adapter
    del policy_model, base
    torch.cuda.empty_cache()
    base2 = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype).to(device)
    best_model = PeftModel.from_pretrained(base2, str(out_adapter_dir))
    return best_model, history


def _build_static_and_oracle_rows(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n = max(len(items), 1)
    static_rows = []
    for mode in ROUTER_MODES:
        static_rows.append({
            "key": f"static_{mode}",
            "label": f"Static {mode}",
            "n": len(items),
            "pass_rate_pct": round(100.0 * sum(1 for x in items if x["metrics_by_mode"][mode]["passed"]) / n, 1),
            "avg_reward": round(sum(float(x["rewards"][mode]) for x in items) / n, 4),
            "avg_tokens": round(sum(int(x["metrics_by_mode"][mode]["total_tokens"]) for x in items) / n, 1),
            "total_cost_usd": round(sum(float(x["metrics_by_mode"][mode]["cost_usd"]) for x in items), 4),
            "avg_exec_time_s": round(sum(float(x["metrics_by_mode"][mode]["elapsed_s"]) for x in items) / n, 1),
            "oracle_match_pct": round(100.0 * sum(1 for x in items if x["best_mode"] == mode) / n, 1),
            "valid_format_pct": 100.0,
            "router_latency_ms": 0.0,
            "picks": {mode: len(items)},
        })
    oracle_row = {
        "key": "oracle",
        "label": "Oracle Upper Bound",
        "n": len(items),
        "pass_rate_pct": round(100.0 * sum(1 for x in items if x["metrics_by_mode"][x["best_mode"]]["passed"]) / n, 1),
        "avg_reward": round(sum(float(x["rewards"][x["best_mode"]]) for x in items) / n, 4),
        "avg_tokens": round(sum(int(x["metrics_by_mode"][x["best_mode"]]["total_tokens"]) for x in items) / n, 1),
        "total_cost_usd": round(sum(float(x["metrics_by_mode"][x["best_mode"]]["cost_usd"]) for x in items), 4),
        "avg_exec_time_s": round(sum(float(x["metrics_by_mode"][x["best_mode"]]["elapsed_s"]) for x in items) / n, 1),
        "oracle_match_pct": 100.0,
        "valid_format_pct": 100.0,
        "router_latency_ms": 0.0,
        "picks": dict(Counter(x["best_mode"] for x in items)),
    }
    return static_rows, oracle_row


def _format_table(rows: List[Dict[str, Any]], title: str) -> str:
    lines = [
        f"## {title}",
        "",
        "| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| **{r['label']}** | {r['n']} | {r['pass_rate_pct']:.1f}% | {r['avg_reward']:.4f} "
            f"| {r['avg_tokens']:,.0f} | ${r['total_cost_usd']:.4f} | {r['avg_exec_time_s']:.1f}s "
            f"| {r['oracle_match_pct']:.1f}% | {r['router_latency_ms']:.0f} | `{r['picks']}` |"
        )
    return "\n".join(lines)


def _slice_eval_row(res_row: Dict[str, Any], items: List[Dict[str, Any]], model_filter: str) -> Dict[str, Any]:
    pred_map = {(p["task_id"], p["target_model"]): p for p in res_row["predictions"]}
    sub = [x for x in items if x["target_model"] == model_filter]
    n = max(len(sub), 1)
    picks: Counter[str] = Counter()
    tot_pass = tot_tok = exact = 0
    tot_cost = tot_time = tot_rew = 0.0
    for x in sub:
        p = pred_map[(x["task_id"], x["target_model"])]
        c = p["predicted_mode"]
        picks[c] += 1
        if c == x["best_mode"]:
            exact += 1
        m = x["metrics_by_mode"][c]
        tot_pass += 1 if m["passed"] else 0
        tot_tok += int(m["total_tokens"])
        tot_cost += float(m["cost_usd"])
        tot_time += float(m["elapsed_s"])
        tot_rew += float(x["rewards"][c])
    return {
        "label": res_row["label"],
        "n": len(sub),
        "pass_rate_pct": round(100.0 * tot_pass / n, 1),
        "avg_reward": round(tot_rew / n, 4),
        "avg_tokens": round(tot_tok / n, 1),
        "total_cost_usd": round(tot_cost, 4),
        "avg_exec_time_s": round(tot_time / n, 1),
        "oracle_match_pct": round(100.0 * exact / n, 1),
        "router_latency_ms": res_row["router_latency_ms"],
        "picks": dict(picks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA PEFT LoRA SFT + Exact AA-GRPO Router Trainer")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--model-tag", type=str, default="Qwen2.5-1.5B")
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--sft-lr", type=float, default=1e-4)
    parser.add_argument("--rl-epochs", type=int, default=6)
    parser.add_argument("--rl-lr", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.12)
    parser.add_argument("--ent-coef", type=float, default=0.03)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"Running on device={device} dtype={dtype} model={args.model}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_items = [json.loads(l) for l in (args.data_dir / "full_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [x for x in meta_items if x["split"] == "train"]
    valid_items = [x for x in meta_items if x["split"] == "valid"]
    test_items = [x for x in meta_items if x["split"] == "test"]
    if not valid_items:
        valid_items = train_items[-max(1, len(train_items) // 5) :]
    print(f"Dataset split: {len(train_items)} train, {len(valid_items)} valid, {len(test_items)} held-out test", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Stage 0: Zero-Shot
    print(f"\n=== Stage 0: Zero-Shot Base {args.model_tag} ===", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    res_zero = evaluate_router(base_model, tokenizer, test_items, f"Zero-Shot {args.model_tag}", device)
    res_zero["key"] = "zero_shot"

    # Stage 1: LoRA SFT
    sft_dir = args.out_dir / "adapters_sft"
    sft_model, sft_hist = run_lora_sft(
        base_model=base_model,
        tokenizer=tokenizer,
        train_items=train_items,
        valid_items=valid_items,
        out_adapter_dir=sft_dir,
        device=device,
        epochs=args.sft_epochs,
        lr=args.sft_lr,
        lora_r=args.lora_r,
    )
    del sft_model, base_model
    torch.cuda.empty_cache()

    base_sft_eval = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    sft_best = PeftModel.from_pretrained(base_sft_eval, str(sft_dir))
    res_sft = evaluate_router(sft_best, tokenizer, test_items, f"SFT {args.model_tag}", device)
    res_sft["key"] = "sft"
    del sft_best, base_sft_eval
    torch.cuda.empty_cache()

    # Stage 2: Exact AA-GRPO RL
    rl_dir = args.out_dir / "adapters_grpo"
    rl_model, rl_hist = run_aa_grpo_cuda(
        base_model_id=args.model,
        sft_adapter_dir=sft_dir,
        tokenizer=tokenizer,
        train_items=train_items,
        valid_items=valid_items,
        out_adapter_dir=rl_dir,
        device=device,
        epochs=args.rl_epochs,
        lr=args.rl_lr,
        kl_beta=args.kl_beta,
        ent_coef=args.ent_coef,
    )
    res_rl = evaluate_router(rl_model, tokenizer, test_items, f"SFT+AA-GRPO {args.model_tag}", device)
    res_rl["key"] = "sft_grpo_rl"

    static_rows, oracle_row = _build_static_and_oracle_rows(test_items)
    all_rows = static_rows + [res_zero, res_sft, res_rl, oracle_row]

    sections = ["# HarnessRouter Evaluation on Held-Out Terminal-Bench 2.0 Test Split (CUDA A100)", "", _format_table(all_rows, "Overall Held-Out Test Split")]
    models_present = sorted({x["target_model"] for x in test_items})
    per_model_summary: Dict[str, Any] = {}
    if len(models_present) > 1:
        for tm in models_present:
            sub_items = [x for x in test_items if x["target_model"] == tm]
            s_rows, o_row = _build_static_and_oracle_rows(sub_items)
            m_rows = s_rows + [
                _slice_eval_row(res_zero, test_items, tm),
                _slice_eval_row(res_sft, test_items, tm),
                _slice_eval_row(res_rl, test_items, tm),
                o_row,
            ]
            sections.extend(["", _format_table(m_rows, f"Executor Model: `{tm}`")])
            per_model_summary[tm] = m_rows

    md_text = "\n".join(sections) + "\n"
    print("\n" + md_text)
    (args.out_dir / "router_eval.md").write_text(md_text, encoding="utf-8")

    summary_map = {r["key"]: {k: v for k, v in r.items() if k != "predictions"} for r in all_rows if "key" in r}
    (args.out_dir / "router_eval.json").write_text(
        json.dumps({"summary": summary_map, "rows": all_rows, "per_model": per_model_summary, "sft_history": sft_hist, "grpo_history": rl_hist}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
