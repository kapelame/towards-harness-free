"""Live End-to-End Routed Execution Runner: Local Qwen Router -> DeepSeek on Harbor TB2.

Supports BOTH Apple MLX (`--backend mlx`, local Mac + Docker) AND NVIDIA CUDA PEFT
(`--backend cuda`, NYU HPC A100 + Singularity).

For every held-out test task:
  1. Runs the trained small Qwen HarnessRouter (<0.2s, $0) to pick the harness mode.
  2. Executes DeepSeek live inside Harbor using `--ak ablation_level=<routed_mode>`.
  3. Aggregates live pass rate, cost, tokens, and latency against static L0/L2/L4/L5 baselines!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from thf.config import load_dotenv, load_model_registry
from thf.deep_analysis import load_task_metadata
from thf.router.dataset import ROUTER_MODES, ROUTER_SYSTEM_PROMPT, build_task_prompt

ROOT_DIR = Path(__file__).resolve().parents[3]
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


def _route_tasks_mlx(base_model: str, adapter_path: Path, prompts: List[Tuple[str, str]]) -> Dict[str, Dict[str, Any]]:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    r_model, r_tok = load(base_model, adapter_path=str(adapter_path))
    greedy = make_sampler(temp=0.0)
    decisions: Dict[str, Dict[str, Any]] = {}
    for tid, user_prompt in prompts:
        chat = r_tok.apply_chat_template(
            [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        out = generate(r_model, r_tok, prompt=chat, max_tokens=24, sampler=greedy, verbose=False)
        mode, strict = parse_predicted_mode(out)
        chosen = mode if mode in ROUTER_MODES else "L2_no_prompt_rules"
        decisions[tid] = {"mode": chosen, "strict": strict, "raw": out.strip()[:160]}
    return decisions


def _route_tasks_cuda(base_model: str, adapter_path: Path, prompts: List[Tuple[str, str]]) -> Dict[str, Dict[str, Any]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tok = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()

    decisions: Dict[str, Dict[str, Any]] = {}
    with torch.no_grad():
        for tid, user_prompt in prompts:
            msgs = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
            try:
                chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(chat, return_tensors="pt").to(device)
            gen_ids = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
            out = tok.decode(gen_ids[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            mode, strict = parse_predicted_mode(out)
            chosen = mode if mode in ROUTER_MODES else "L2_no_prompt_rules"
            decisions[tid] = {"mode": chosen, "strict": strict, "raw": out.strip()[:160]}
    return decisions


def main() -> None:
    parser = argparse.ArgumentParser(description="Live End-to-End Routed DeepSeek Evaluation")
    parser.add_argument("--backend", type=str, default="cuda", choices=["cuda", "mlx"])
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--executor-model", type=str, default="deepseek-v4-pro")
    parser.add_argument("--tasks-file", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT_DIR / "datasets" / "terminal-bench-2.0")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--concurrent", type=int, default=6)
    parser.add_argument("--env-type", type=str, default="singularity", choices=["docker", "singularity"])
    parser.add_argument("--singularity-cache-dir", type=Path, default=None)
    parser.add_argument("--route-only", action="store_true", help="Only run router inference on GPU and save routing_decisions.json")
    parser.add_argument("--decisions-file", type=Path, default=None, help="Load precomputed routing_decisions.json and execute live on CPU node")
    args = parser.parse_args()

    registry = load_model_registry()
    _ = registry[args.executor_model]
    task_ids = [l.strip() for l in args.tasks_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    tmeta = load_task_metadata(args.dataset_dir)

    run_root = ROOT_DIR / "runs" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)

    if args.decisions_file and args.decisions_file.exists():
        decisions = json.loads(args.decisions_file.read_text(encoding="utf-8"))
        routing_s = 0.0
        print(f"Loaded precomputed routing decisions for {len(decisions)} tasks from {args.decisions_file}", flush=True)
    else:
        assert args.adapter_path is not None, "--adapter-path is required unless --decisions-file is provided"
        prompts = [(tid, build_task_prompt(tid, args.dataset_dir, tmeta, args.executor_model)) for tid in task_ids]
        print(f"Routing {len(task_ids)} tasks using {args.backend} ({args.base_model} + {args.adapter_path})...", flush=True)
        t0 = time.monotonic()
        if args.backend == "cuda":
            decisions = _route_tasks_cuda(args.base_model, args.adapter_path, prompts)
        else:
            decisions = _route_tasks_mlx(args.base_model, args.adapter_path, prompts)
        routing_s = time.monotonic() - t0
        (run_root / "routing_decisions.json").write_text(json.dumps(decisions, indent=2, ensure_ascii=False), encoding="utf-8")

    by_mode: Dict[str, List[str]] = {m: [] for m in ROUTER_MODES}
    for tid, info in decisions.items():
        by_mode[info["mode"]].append(tid)

    print(f"Routed {len(decisions)} tasks in {routing_s:.2f}s ({routing_s*1000/max(len(decisions),1):.0f}ms/task): "
          f"{ {k: len(v) for k, v in by_mode.items() if v} }", flush=True)

    if args.route_only:
        print(f"Saved {run_root / 'routing_decisions.json'} (--route-only mode; skipping live execution).")
        return

    env = os.environ.copy()
    env.update(load_dotenv())
    for mode, tids in by_mode.items():
        if not tids:
            continue
        bucket_file = run_root / f"tasks_{mode}.txt"
        bucket_file.write_text("\n".join(tids) + "\n", encoding="utf-8")
        cmd = [
            sys.executable, str(ROOT_DIR / "scripts" / "run_harbor_sweep.py"),
            "--dataset-path", str(args.dataset_dir),
            "--tasks-file", str(bucket_file),
            "--models", args.executor_model,
            "--levels", mode,
            "--cloud-concurrent", str(args.concurrent),
            "--env-type", args.env_type,
            "--skip-existing",
            "--run-name", args.run_name,
        ]
        if args.singularity_cache_dir:
            cmd.extend(["--singularity-cache-dir", str(args.singularity_cache_dir)])
        print(f"\n=== Live {args.executor_model} Execution for Routed Bucket {mode} ({len(tids)} tasks) ===", flush=True)
        subprocess.run(cmd, env=env, check=False)

    tot_pass, tot_n, tot_tok, tot_cost, tot_sec = 0, 0, 0, 0.0, 0.0
    for mp in sorted(run_root.rglob("metrics.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        tot_n += 1
        tot_pass += 1 if m.get("passed") else 0
        tot_tok += int(m.get("total_tokens") or 0)
        tot_cost += float(m.get("estimated_cost_usd") or 0.0)
        tot_sec += float(m.get("elapsed_s") or 0.0)

    summary = {
        "run_name": args.run_name,
        "executor_model": args.executor_model,
        "n_tasks": tot_n,
        "live_pass_rate_pct": round(100.0 * tot_pass / max(tot_n, 1), 1),
        "live_avg_tokens": round(tot_tok / max(tot_n, 1), 1),
        "live_total_cost_usd": round(tot_cost, 4),
        "live_avg_time_s": round(tot_sec / max(tot_n, 1), 1),
        "router_overhead_ms_per_task": round(routing_s * 1000.0 / max(len(task_ids), 1), 1),
        "mode_counts": {k: len(v) for k, v in by_mode.items() if v},
    }
    (run_root / "live_routed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== LIVE ROUTED DEEPSEEK SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
