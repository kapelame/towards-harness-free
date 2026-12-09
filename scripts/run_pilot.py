#!/usr/bin/env python3
"""Phase 0 Pilot Runner for Towards Harness-Free.

Supports BOTH:
  - Unified `dsh` controlled subtractive ablations (--models + --levels)
  - Native 1st-Party CLI baselines (--native-targets: claude, codex, kimi, qwen, gemini)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from thf.analyzer import load_records, render_latex, render_markdown, summarize  # noqa: E402
from thf.cli_driver import NATIVE_TARGETS, run_native_cli_task  # noqa: E402
from thf.config import list_ablation_levels, load_model_registry  # noqa: E402
from thf.dsh_driver import run_dsh_task  # noqa: E402
from thf.pilot_suite import get_pilot_tasks  # noqa: E402
from thf.trajectory_parser import metrics_to_dict, parse_trajectory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Towards Harness-Free Phase 0 Pilot")
    parser.add_argument(
        "--models",
        type=str,
        default="deepseek-v4-flash",
        help="Comma-separated dsh model aliases from configs/models.yaml (use '' to skip dsh)",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default="L0_full,L2_no_prompt_rules,L4_shell_only,L5_near_free",
        help="Comma-separated ablation levels from configs/dsh/ablations/",
    )
    parser.add_argument(
        "--native-targets",
        type=str,
        default="",
        help=f"Comma-separated native CLI targets. Available: {','.join(sorted(NATIVE_TARGETS.keys()))}",
    )
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated pilot task IDs or 'all'")
    parser.add_argument("--timeout", type=int, default=240, help="Per-task timeout in seconds")
    parser.add_argument("--run-name", type=str, default=None, help="Output folder name under runs/")
    args = parser.parse_args()

    registry = load_model_registry()
    all_levels = set(list_ablation_levels())
    all_tasks = get_pilot_tasks()

    model_aliases = [m.strip() for m in args.models.split(",") if m.strip()]
    levels = [l.strip() for l in args.levels.split(",") if l.strip()] if model_aliases else []
    native_aliases = [n.strip() for n in args.native_targets.split(",") if n.strip()]
    task_ids = list(all_tasks.keys()) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]

    for m in model_aliases:
        if m not in registry:
            raise SystemExit(f"Unknown model alias '{m}'. Available: {sorted(registry.keys())}")
    for l in levels:
        if l not in all_levels:
            raise SystemExit(f"Unknown ablation level '{l}'. Available: {sorted(all_levels)}")
    for n in native_aliases:
        if n not in NATIVE_TARGETS:
            raise SystemExit(f"Unknown native target '{n}'. Available: {sorted(NATIVE_TARGETS.keys())}")
    for t in task_ids:
        if t not in all_tasks:
            raise SystemExit(f"Unknown task '{t}'. Available: {sorted(all_tasks.keys())}")

    run_name = args.run_name or f"pilot_{time.strftime('%Y%m%d_%H%M%S')}"
    out_root = ROOT_DIR / "runs" / run_name
    out_root.mkdir(parents=True, exist_ok=True)

    total = (len(model_aliases) * len(levels) + len(native_aliases)) * len(task_ids)
    idx = 0
    print(f"Starting Pilot '{run_name}': {total} total runs")

    # 1. Unified dsh controlled ablation runs
    for alias in model_aliases:
        model = registry[alias]
        for lvl in levels:
            for tid in task_ids:
                idx += 1
                task = all_tasks[tid]
                cell_dir = out_root / alias / lvl / tid
                ws_dir = cell_dir / "workspace"
                ws_dir.mkdir(parents=True, exist_ok=True)
                task.setup_fn(ws_dir)

                print(f"[{idx}/{total}] dsh | {alias} | {lvl} | {tid} ...", flush=True)
                run_dsh_task(
                    model=model,
                    ablation_level=lvl,
                    task_id=tid,
                    prompt=task.prompt,
                    workspace_dir=ws_dir,
                    run_dir=cell_dir,
                    timeout_s=args.timeout,
                )
                passed, verify_msg = task.verify_fn(ws_dir)
                run_meta = json.loads((cell_dir / "run_meta.json").read_text(encoding="utf-8"))
                metrics = parse_trajectory(run_meta=run_meta, model=model, passed=passed)
                mdict = metrics_to_dict(metrics)
                mdict["verify_msg"] = verify_msg
                mdict["axis"] = task.axis
                (cell_dir / "metrics.json").write_text(json.dumps(mdict, indent=2, ensure_ascii=False), encoding="utf-8")

                status = "PASS" if passed else f"FAIL ({metrics.failure_category})"
                print(
                    f"    -> {status} | {metrics.elapsed_s:.1f}s | steps={metrics.n_steps} "
                    f"| tools={metrics.n_tool_calls} (err={metrics.n_tool_errors}) "
                    f"| tokens={metrics.total_tokens} | {verify_msg}",
                    flush=True,
                )

    # 2. Native 1st-Party CLI baseline runs
    for n_alias in native_aliases:
        target = NATIVE_TARGETS[n_alias]
        for tid in task_ids:
            idx += 1
            task = all_tasks[tid]
            cell_dir = out_root / n_alias / target.mode / tid
            ws_dir = cell_dir / "workspace"
            ws_dir.mkdir(parents=True, exist_ok=True)
            task.setup_fn(ws_dir)

            print(f"[{idx}/{total}] cli | {n_alias} | {target.mode} | {tid} ...", flush=True)
            meta = run_native_cli_task(
                target=target,
                task_id=tid,
                prompt=task.prompt,
                workspace_dir=ws_dir,
                run_dir=cell_dir,
                timeout_s=args.timeout,
            )
            passed, verify_msg = task.verify_fn(ws_dir)
            mdict = {
                "task_id": tid,
                "axis": task.axis,
                "model_alias": target.alias,
                "model_family": target.family,
                "model_tier": target.tier,
                "ablation_level": target.mode,
                "passed": passed,
                "elapsed_s": meta.get("elapsed_s", 0.0),
                "timed_out": meta.get("timed_out", False),
                "n_tools_exposed": 0,
                "total_tokens": meta.get("total_tokens", 0),
                "input_tokens": meta.get("input_tokens", 0),
                "output_tokens": meta.get("output_tokens", 0),
                "estimated_cost_usd": 0.0,
                "n_tool_calls": meta.get("n_tool_calls", 0),
                "harness_tax_ratio": 0.0,
                "emergent_search_calls": 0,
                "emergent_batch_edit_calls": 0,
                "emergent_scratchpad_calls": 0,
                "emergent_output_budget_calls": 0,
                "failure_category": "none" if passed else ("timeout" if meta.get("timed_out") else "wrong_solution"),
                "verify_msg": verify_msg,
            }
            (cell_dir / "metrics.json").write_text(json.dumps(mdict, indent=2, ensure_ascii=False), encoding="utf-8")
            status = "PASS" if passed else f"FAIL ({mdict['failure_category']})"
            print(
                f"    -> {status} | {mdict['elapsed_s']:.1f}s | tools={mdict['n_tool_calls']} "
                f"| tokens={mdict['total_tokens']} | {verify_msg}",
                flush=True,
            )

    records = load_records(out_root)
    rows = summarize(records)
    md = render_markdown(rows)
    (out_root / "summary.md").write_text(md, encoding="utf-8")
    (out_root / "table_main.tex").write_text(render_latex(rows), encoding="utf-8")
    print("\n=== PILOT SUMMARY ===")
    print(md)


if __name__ == "__main__":
    main()
