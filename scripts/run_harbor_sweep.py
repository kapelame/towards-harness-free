#!/usr/bin/env python3
"""Run a controlled Model × dsh-Ablation sweep on any Harbor benchmark dataset.

Supports:
  - terminal-bench-sample@2.0 / terminal-bench@2.0 / terminal-bench-pro@1.0
  - swebench-verified@1.0 / swebenchpro@1.0 / swebench_multilingual@1.0
  - gaia@1.0 / livecodebench@6.0

Example (small-scale Terminal-Bench 2.0 pilot):
  python3 scripts/run_harbor_sweep.py \
    --dataset terminal-bench@2.0 \
    --n-tasks 8 \
    --models qwen3.5-9b-local,qwen4-35b-a3b-local,deepseek-v4-flash,deepseek-v4-pro \
    --levels L0_full,L4_shell_only,L5_near_free
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from thf.analyzer import load_records, render_latex, render_markdown, summarize  # noqa: E402
from thf.config import list_ablation_levels, load_dotenv, load_model_registry  # noqa: E402
from thf.trajectory_parser import metrics_to_dict, parse_trajectory  # noqa: E402


def _extract_reward(result_json_path: Path) -> bool | None:
    try:
        data = json.loads(result_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    vr = data.get("verifier_result") or {}
    rewards = vr.get("rewards") or {}
    if "reward" in rewards:
        return float(rewards["reward"]) >= 1.0
    if rewards:
        vals = [float(v) for v in rewards.values() if isinstance(v, (int, float))]
        if vals:
            return all(v >= 1.0 for v in vals)
    return None


def _collect_harbor_metrics(
    job_root: Path,
    *,
    model_alias: str,
    model_family: str,
    model_tier: str,
    price_in: float,
    price_out: float,
    ablation_level: str,
) -> int:
    """Merge Harbor trial result.json rewards with our agent/thf_metrics.json."""
    count = 0
    for res_path in sorted(job_root.rglob("result.json")):
        trial_dir = res_path.parent
        agent_dir = trial_dir / "agent"
        if not agent_dir.exists():
            continue
        try:
            res_data = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        passed = _extract_reward(res_path)
        session_logs = sorted(agent_dir.rglob("session*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        elapsed_s = 0.0
        ae = res_data.get("agent_execution") or {}
        t0, t1 = ae.get("started_at"), ae.get("finished_at")
        if t0 and t1:
            from datetime import datetime
            try:
                elapsed_s = round(
                    max(
                        (datetime.fromisoformat(t1.replace("Z", "+00:00")) - datetime.fromisoformat(t0.replace("Z", "+00:00"))).total_seconds(),
                        0.0,
                    ),
                    3,
                )
            except Exception:
                pass

        run_meta = {
            "task_id": res_data.get("task_name") or trial_dir.name,
            "model_alias": model_alias,
            "model_family": model_family,
            "model_tier": model_tier,
            "ablation_level": ablation_level,
            "elapsed_s": elapsed_s,
            "timed_out": bool((res_data.get("exception_info") or {}).get("exception_type") == "AgentTimeoutError"),
            "session_jsonl_path": str(session_logs[0]) if session_logs else None,
        }
        m = metrics_to_dict(parse_trajectory(run_meta=run_meta, model=None, passed=passed))
        # Cache-aware cost estimate (cache read ~10% of uncached input price)
        in_tok = int(m.get("input_tokens") or 0)
        cache_tok = int(m.get("cache_read_tokens") or 0)
        out_tok = int(m.get("output_tokens") or 0)
        m["estimated_cost_usd"] = round(
            (in_tok / 1_000_000.0) * price_in
            + (cache_tok / 1_000_000.0) * (price_in * 0.1)
            + (out_tok / 1_000_000.0) * price_out,
            6,
        )

        (trial_dir / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Harbor Model × dsh-Ablation Sweep")
    parser.add_argument("--dataset", type=str, default="terminal-bench@2.0")
    parser.add_argument("--dataset-path", type=Path, default=None, help="Optional local dataset directory (uses harbor --path)")
    parser.add_argument("--tasks-file", type=Path, default=None, help="Optional file with one pinned task name per line")
    parser.add_argument("--n-tasks", type=int, default=0, help="Max tasks to run (0 = all selected)")
    parser.add_argument("--include-task", action="append", default=[], help="Optional glob task filter (repeatable)")
    parser.add_argument("--models", type=str, required=True, help="Comma-separated model aliases from configs/models.yaml")
    parser.add_argument("--levels", type=str, default="L0_full,L2_no_prompt_rules,L4_shell_only,L5_near_free")
    parser.add_argument("--cloud-concurrent", type=int, default=4)
    parser.add_argument("--local-concurrent", type=int, default=1)
    parser.add_argument("--env-type", type=str, default="docker", choices=["docker", "singularity"], help="Harbor container backend (use singularity on NYU HPC)")
    parser.add_argument("--singularity-cache-dir", type=Path, default=None, help="Shared .sif image cache dir when --env-type singularity")
    parser.add_argument("--skip-existing", action="store_true", help="Skip (model, level) cells that already have complete metrics")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    include_tasks = list(args.include_task)
    if args.tasks_file:
        for raw in args.tasks_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                include_tasks.append(line)

    registry = load_model_registry()
    all_levels = set(list_ablation_levels())
    model_aliases = [m.strip() for m in args.models.split(",") if m.strip()]
    levels = [l.strip() for l in args.levels.split(",") if l.strip()]

    for m in model_aliases:
        if m not in registry:
            raise SystemExit(f"Unknown model alias '{m}'. Available: {sorted(registry.keys())}")
    for l in levels:
        if l not in all_levels:
            raise SystemExit(f"Unknown level '{l}'. Available: {sorted(all_levels)}")

    ds_slug = args.dataset.replace("@", "_").replace("/", "_")
    run_name = args.run_name or f"harbor_{ds_slug}_{time.strftime('%Y%m%d_%H%M%S')}"
    sweep_root = ROOT_DIR / "runs" / run_name
    sweep_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(load_dotenv())
    env["PYTHONPATH"] = f"{ROOT_DIR / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    for alias in model_aliases:
        spec = registry[alias]
        n_conc = args.local_concurrent if "local" in spec.provider or "local" in spec.tier else args.cloud_concurrent
        for lvl in levels:
            cell_jobs_dir = sweep_root / alias / lvl
            cell_jobs_dir.mkdir(parents=True, exist_ok=True)
            expected_n = len(include_tasks) if include_tasks else args.n_tasks
            if args.skip_existing and expected_n > 0:
                existing = list(cell_jobs_dir.rglob("metrics.json"))
                if len(existing) >= expected_n:
                    print(f"\n=== SKIP EXISTING ({len(existing)}/{expected_n}): {alias} | {lvl} ===", flush=True)
                    continue

            env_arg = (
                "thf.nyu_singularity_env:NyuSingularityEnvironment"
                if args.env_type == "singularity"
                else args.env_type
            )
            cmd: List[str] = [
                "harbor", "run",
                "--env", env_arg,
                "--agent", "thf.harbor_dsh_agent:DshAblationAgent",
                "--model", f"{spec.provider}/{spec.model_id}",
                "--ak", f"ablation_level={lvl}",
                "--jobs-dir", str(cell_jobs_dir),
                "--job-name", f"{alias}_{lvl}",
                "--n-concurrent", str(n_conc),
                "--yes",
            ]
            if args.env_type == "singularity" and args.singularity_cache_dir:
                args.singularity_cache_dir.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--ek", f"singularity_image_cache_dir={args.singularity_cache_dir}"])
            if args.dataset_path:
                cmd.extend(["--path", str(args.dataset_path)])
            else:
                cmd.extend(["--dataset", args.dataset])
            if args.n_tasks > 0:
                cmd.extend(["--n-tasks", str(args.n_tasks)])
            for inc in include_tasks:
                cmd.extend(["--include-task-name", inc])

            print(f"\n=== HARBOR SWEEP: {args.dataset_path or args.dataset} | {alias} | {lvl} (conc={n_conc}) ===", flush=True)
            subprocess.run(cmd, env=env, check=False)

            n_collected = _collect_harbor_metrics(
                cell_jobs_dir,
                model_alias=spec.alias,
                model_family=spec.family,
                model_tier=spec.tier,
                price_in=spec.price_in_per_1m,
                price_out=spec.price_out_per_1m,
                ablation_level=lvl,
            )
            print(f"    Collected {n_collected} trial metrics under {cell_jobs_dir}", flush=True)

    records = load_records(sweep_root)
    if records:
        rows = summarize(records)
        md = render_markdown(rows)
        (sweep_root / "summary.md").write_text(md, encoding="utf-8")
        (sweep_root / "table_main.tex").write_text(render_latex(rows), encoding="utf-8")
        print("\n=== HARBOR SWEEP SUMMARY ===")
        print(md)
    else:
        print("No completed trial metrics found.")


if __name__ == "__main__":
    main()
