"""Stage 1 (LoRA SFT) + Stage 2 (Exact All-Action Verifiable GRPO RL) Trainer on Apple MLX.

Trains a local small Qwen router (default: cached Qwen2.5-Coder-1.5B-Instruct-4bit)
on real Terminal-Bench 2.0 multi-level execution trajectories:
  0. Zero-Shot Base Qwen Router
  1. Stage 1: MLX LoRA SFT on train.jsonl (strictly disjoint valid/test)
  2. Stage 2: Native MLX All-Action Verifiable GRPO (`AA-GRPO`), which computes exact
     expected group-relative advantage over all 4 verifiable harness modes
     {L0_full, L2_no_prompt_rules, L4_shell_only, L5_near_free} with exact KL anchoring
     to the SFT reference policy, entropy regularization, gradient clipping, and
     validation-selected checkpointing (zero rollout variance, zero mode collapse).
  3. Held-out test evaluation comparing Static L0/L2/L4/L5, Zero-Shot, SFT, SFT+AA-GRPO,
     and Oracle Upper Bound (both overall and per target executor model).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from thf.router.dataset import ROUTER_MODES

RE_MODE = re.compile(r"<mode>\s*(L0_full|L2_no_prompt_rules|L4_shell_only|L5_near_free)\s*</mode>", re.IGNORECASE)
RE_FALLBACK_MODE = re.compile(r"\b(L0_full|L2_no_prompt_rules|L4_shell_only|L5_near_free)\b")


def parse_predicted_mode(text: str) -> Tuple[Optional[str], bool]:
    """Return (mode_name_or_None, strict_tag_valid)."""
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
    return tokenizer.apply_chat_template(
        messages[:2],  # system + user only
        tokenize=False,
        add_generation_prompt=True,
    )


def _get_prefix_and_digit_ids(tokenizer: Any) -> Tuple[List[int], mx.array]:
    """Verify and return (shared '<mode>L' prefix ids, shape-(4,) action digit token ids)."""
    pref = tokenizer.encode("<mode>L", add_special_tokens=False)
    digit_ids: List[int] = []
    for m in ROUTER_MODES:
        full = tokenizer.encode(f"<mode>{m}</mode>", add_special_tokens=False)
        assert full[: len(pref)] == pref, f"Mode {m} does not share prefix {pref}: {full}"
        digit_ids.append(full[len(pref)])
    return pref, mx.array(digit_ids, dtype=mx.int32)


def _action_logprobs_single_pass(
    model: Any,
    prompt_with_prefix_ids: List[int],
    digit_ids: mx.array,
) -> mx.array:
    """Single forward pass returning shape (4,) exact next-token log-probs over {0,2,4,5}."""
    x = mx.array([prompt_with_prefix_ids], dtype=mx.int32)
    logits = model(x)  # (1, T, V)
    last_logits = logits[0, -1, :]  # (V,)
    lse = mx.logsumexp(last_logits)
    return mx.take(last_logits, digit_ids) - lse


def evaluate_router_on_items(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    label: str,
    use_argmax_logprob: bool = False,
) -> Dict[str, Any]:
    """Evaluate router deterministically on held-out items via free-form greedy generation."""
    t0 = time.monotonic()
    picks: Counter[str] = Counter()
    valid_fmt = 0
    exact_oracle_match = 0
    tot_pass = 0
    tot_tok = 0
    tot_cost = 0.0
    tot_time = 0.0
    tot_reward = 0.0
    per_item: List[Dict[str, Any]] = []

    pref_ids, digit_ids = _get_prefix_and_digit_ids(tokenizer)
    greedy = make_sampler(temp=0.0)

    for item in items:
        prompt = format_chat_prompt(tokenizer, item["messages"])
        if use_argmax_logprob:
            p_ids = tokenizer.encode(prompt) + pref_ids
            lps = _action_logprobs_single_pass(model, p_ids, digit_ids)
            mx.eval(lps)
            idx = int(mx.argmax(lps).item())
            chosen = ROUTER_MODES[idx]
            strict = True
            out = f"<mode>{chosen}</mode>"
        else:
            out = generate(model, tokenizer, prompt=prompt, max_tokens=24, sampler=greedy, verbose=False)
            pred_mode, strict = parse_predicted_mode(out)
            chosen = pred_mode if pred_mode in ROUTER_MODES else "L2_no_prompt_rules"

        if strict:
            valid_fmt += 1
        picks[chosen] += 1
        if chosen == item["best_mode"]:
            exact_oracle_match += 1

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
    router_lat_ms = (time.monotonic() - t0) * 1000.0 / n
    return {
        "label": label,
        "n": len(items),
        "pass_rate_pct": round(100.0 * tot_pass / n, 1),
        "avg_reward": round(tot_reward / n, 4),
        "avg_tokens": round(tot_tok / n, 1),
        "total_cost_usd": round(tot_cost, 4),
        "avg_exec_time_s": round(tot_time / n, 1),
        "oracle_match_pct": round(100.0 * exact_oracle_match / n, 1),
        "valid_format_pct": round(100.0 * valid_fmt / n, 1),
        "router_latency_ms": round(router_lat_ms, 1),
        "picks": dict(picks),
        "predictions": per_item,
    }


def _eval_expected_reward(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    pref_ids: List[int],
    digit_ids: mx.array,
) -> Tuple[float, float]:
    """Return (greedy_avg_reward, expected_avg_reward) on a split in 1 pass per item."""
    if not items:
        return 0.0, 0.0
    g_sum, e_sum = 0.0, 0.0
    for item in items:
        p_ids = tokenizer.encode(format_chat_prompt(tokenizer, item["messages"])) + pref_ids
        lps = _action_logprobs_single_pass(model, p_ids, digit_ids)
        probs = mx.exp(lps - mx.logsumexp(lps))
        mx.eval(probs)
        p_list = [float(x) for x in probs.tolist()]
        r_list = [float(item["rewards"][m]) for m in ROUTER_MODES]
        best_idx = max(range(len(ROUTER_MODES)), key=lambda i: p_list[i])
        g_sum += r_list[best_idx]
        e_sum += sum(pi * ri for pi, ri in zip(p_list, r_list))
    return g_sum / len(items), e_sum / len(items)


def _save_lora_weights(model: Any, sft_adapter_dir: Path, out_adapter_dir: Path) -> None:
    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg_src = sft_adapter_dir / "adapter_config.json"
    if cfg_src.exists():
        (out_adapter_dir / "adapter_config.json").write_text(cfg_src.read_text(encoding="utf-8"), encoding="utf-8")
    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(out_adapter_dir / "adapters.safetensors"), adapter_weights)


def run_aa_grpo_rl(
    *,
    base_model_id: str,
    sft_adapter_dir: Path,
    train_items: List[Dict[str, Any]],
    valid_items: List[Dict[str, Any]],
    out_adapter_dir: Path,
    epochs: int = 4,
    lr: float = 1.5e-5,
    kl_beta: float = 0.15,
    ent_coef: float = 0.03,
    fmt_coef: float = 0.05,
    seed: int = 42,
) -> Tuple[Any, Any, List[Dict[str, float]]]:
    """Exact All-Action Verifiable GRPO (AA-GRPO) in native Apple MLX.

    For each task prompt x, evaluates exact log-probabilities over all 4 discrete
    harness modes A = {L0, L2, L4, L5}, computes exact zero-variance group-relative
    advantages A(x, a) from real execution rewards R(x, a), and maximizes:
      E_{a ~ p_theta}[A(x, a)] - kl_beta * KL(p_theta || p_ref) + ent_coef * H(p_theta)
      - fmt_coef * NLL_format(theta)
    """
    print(f"\n=== Stage 2: Native MLX Exact All-Action GRPO RL ({epochs} epochs × {len(train_items)} tasks) ===", flush=True)
    policy_model, tokenizer = load(base_model_id, adapter_path=str(sft_adapter_dir))
    ref_model, _ = load(base_model_id, adapter_path=str(sft_adapter_dir))

    policy_model.freeze()
    for _name, mod in policy_model.named_modules():
        if hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
            mod.unfreeze(keys=["lora_a", "lora_b"])
    ref_model.freeze()

    trainable_params = sum(p.size for _, p in tree_flatten(policy_model.trainable_parameters()))
    print(f"  Trainable LoRA parameters: {trainable_params:,}", flush=True)

    pref_ids, digit_ids = _get_prefix_and_digit_ids(tokenizer)

    # Pre-encode prompts & frozen SFT reference distributions once (single-pass per item!)
    cached_train: List[Tuple[List[int], mx.array, mx.array, List[float]]] = []
    for item in train_items:
        p_ids = tokenizer.encode(format_chat_prompt(tokenizer, item["messages"])) + pref_ids
        r_list = [float(item["rewards"][m]) for m in ROUTER_MODES]
        mean_r = sum(r_list) / len(r_list)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in r_list) / len(r_list))
        if std_r < 1e-6:
            continue
        adv = mx.array([(x - mean_r) / (std_r + 1e-6) for x in r_list], dtype=mx.float32)
        ref_lps = _action_logprobs_single_pass(ref_model, p_ids, digit_ids)
        ref_log_p = ref_lps - mx.logsumexp(ref_lps)
        mx.eval(ref_log_p)
        cached_train.append((p_ids, adv, ref_log_p, r_list))

    del ref_model
    mx.clear_cache()

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def loss_fn(model_arg: Any, p_ids: List[int], adv: mx.array, ref_log_p: mx.array) -> Tuple[mx.array, mx.array]:
        lps = _action_logprobs_single_pass(model_arg, p_ids, digit_ids)
        log_p = lps - mx.logsumexp(lps)
        p = mx.exp(log_p)

        exp_adv = mx.sum(p * adv)
        kl = mx.sum(p * (log_p - ref_log_p))
        ent = -mx.sum(p * log_p)
        # Keep probability mass strictly on valid action digits {0,2,4,5}
        fmt_nll = -mx.sum(mx.stop_gradient(p) * lps)
        loss = -exp_adv + kl_beta * kl - ent_coef * ent + fmt_coef * fmt_nll
        return loss, p

    loss_and_grad = nn.value_and_grad(policy_model, lambda m, p_ids, adv, rlp: loss_fn(m, p_ids, adv, rlp)[0])
    rng = random.Random(seed)
    history: List[Dict[str, float]] = []

    val_g0, val_e0 = _eval_expected_reward(policy_model, tokenizer, valid_items, pref_ids, digit_ids)
    best_val_score = val_e0
    _save_lora_weights(policy_model, sft_adapter_dir, out_adapter_dir)
    print(f"  [AA-GRPO Epoch 0/{epochs}] valid_greedy_r={val_g0:.4f} | valid_exp_r={val_e0:.4f} (SFT init)", flush=True)

    step = 0
    for ep in range(1, epochs + 1):
        order = list(range(len(cached_train)))
        rng.shuffle(order)
        ep_losses: List[float] = []
        ep_exp_r: List[float] = []

        for idx in order:
            p_ids, adv, ref_log_p, r_list = cached_train[idx]
            loss_val, grads = loss_and_grad(policy_model, p_ids, adv, ref_log_p)
            grads, _norm = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(policy_model, grads)
            mx.eval(loss_val, policy_model.parameters(), optimizer.state)
            ep_losses.append(float(loss_val.item()))

            lps_now = _action_logprobs_single_pass(policy_model, p_ids, digit_ids)
            p_now = mx.exp(lps_now - mx.logsumexp(lps_now))
            mx.eval(p_now)
            ep_exp_r.append(sum(float(pi) * ri for pi, ri in zip(p_now.tolist(), r_list)))
            step += 1
            if step % 8 == 0:
                mx.clear_cache()

        avg_l = sum(ep_losses) / max(len(ep_losses), 1)
        avg_tr = sum(ep_exp_r) / max(len(ep_exp_r), 1)
        val_g, val_e = _eval_expected_reward(policy_model, tokenizer, valid_items, pref_ids, digit_ids)

        saved_mark = ""
        if val_e >= best_val_score - 1e-4:
            best_val_score = max(best_val_score, val_e)
            _save_lora_weights(policy_model, sft_adapter_dir, out_adapter_dir)
            saved_mark = " ★saved"

        history.append({
            "epoch": ep,
            "steps": step,
            "train_exp_reward": round(avg_tr, 4),
            "valid_greedy_reward": round(val_g, 4),
            "valid_exp_reward": round(val_e, 4),
            "avg_loss": round(avg_l, 4),
        })
        print(
            f"  [AA-GRPO Epoch {ep}/{epochs}] steps={step} | train_exp_r={avg_tr:.4f} "
            f"| valid_greedy_r={val_g:.4f} | valid_exp_r={val_e:.4f} | loss={avg_l:.4f}{saved_mark}",
            flush=True,
        )

    # Reload best validation checkpoint
    del policy_model
    mx.clear_cache()
    best_model, tokenizer = load(base_model_id, adapter_path=str(out_adapter_dir))
    print(f"  Loaded best AA-GRPO adapter from {out_adapter_dir}", flush=True)
    return best_model, tokenizer, history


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
    parser = argparse.ArgumentParser(description="Train HarnessRouter via MLX SFT + Exact AA-GRPO RL")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--model-tag", type=str, default="Qwen-1.5B")
    parser.add_argument("--sft-iters", type=int, default=40)
    parser.add_argument("--sft-lr", type=float, default=5e-5)
    parser.add_argument("--rl-epochs", type=int, default=4)
    parser.add_argument("--rl-lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.15)
    parser.add_argument("--ent-coef", type=float, default=0.03)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_items = [json.loads(l) for l in (args.data_dir / "full_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [x for x in meta_items if x["split"] == "train"]
    valid_items = [x for x in meta_items if x["split"] == "valid"]
    test_items = [x for x in meta_items if x["split"] == "test"]
    if not valid_items:
        valid_items = train_items[-max(1, len(train_items) // 5) :]
    print(f"Loaded router dataset: {len(train_items)} train, {len(valid_items)} valid, {len(test_items)} held-out test")

    # Stage 0: Zero-Shot
    print(f"\n=== Stage 0: Zero-Shot Base {args.model_tag} Router ===", flush=True)
    base_model, base_tok = load(args.model)
    res_zero = evaluate_router_on_items(base_model, base_tok, test_items, f"Zero-Shot {args.model_tag}")
    res_zero["key"] = "zero_shot"
    del base_model
    mx.clear_cache()

    # Stage 1: MLX LoRA SFT
    sft_adapter_dir = args.out_dir / "adapters_sft"
    print(f"\n=== Stage 1: MLX LoRA SFT ({args.sft_iters} iters, lr={args.sft_lr}) ===", flush=True)
    sft_cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", args.model,
        "--train",
        "--data", str(args.data_dir),
        "--adapter-path", str(sft_adapter_dir),
        "--iters", str(args.sft_iters),
        "--batch-size", "2",
        "--learning-rate", str(args.sft_lr),
        "--num-layers", "12",
        "--mask-prompt",
        "--steps-per-report", "10",
        "--steps-per-eval", "20",
        "--val-batches", "4",
    ]
    subprocess.run(sft_cmd, check=True)

    sft_model, sft_tok = load(args.model, adapter_path=str(sft_adapter_dir))
    res_sft = evaluate_router_on_items(sft_model, sft_tok, test_items, f"SFT {args.model_tag}")
    res_sft["key"] = "sft"
    del sft_model
    mx.clear_cache()

    # Stage 2: Exact All-Action GRPO RL
    rl_adapter_dir = args.out_dir / "adapters_grpo"
    rl_model, rl_tok, rl_hist = run_aa_grpo_rl(
        base_model_id=args.model,
        sft_adapter_dir=sft_adapter_dir,
        train_items=train_items,
        valid_items=valid_items,
        out_adapter_dir=rl_adapter_dir,
        epochs=args.rl_epochs,
        lr=args.rl_lr,
        kl_beta=args.kl_beta,
        ent_coef=args.ent_coef,
    )
    res_rl = evaluate_router_on_items(rl_model, rl_tok, test_items, f"SFT+AA-GRPO {args.model_tag}")
    res_rl["key"] = "sft_grpo_rl"

    static_rows, oracle_row = _build_static_and_oracle_rows(test_items)
    all_rows = static_rows + [res_zero, res_sft, res_rl, oracle_row]

    sections = ["# HarnessRouter Evaluation on Held-Out Terminal-Bench 2.0 Test Split", "", _format_table(all_rows, "Overall Held-Out Test Split")]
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
        json.dumps({"summary": summary_map, "rows": all_rows, "per_model": per_model_summary, "grpo_history": rl_hist}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
