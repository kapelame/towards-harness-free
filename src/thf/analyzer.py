"""Aggregator & NeurIPS table generator for Towards Harness-Free experiments."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def load_records(runs_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in sorted(runs_dir.rglob("metrics.json")):
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return records


def summarize(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["model_alias"], r["model_family"], r["model_tier"], r["ablation_level"])].append(r)

    # First pass: compute L0 baseline per model for Delta_strip
    l0_pass: Dict[str, float] = {}
    for (alias, _fam, _tier, lvl), items in groups.items():
        if lvl == "L0_full":
            l0_pass[alias] = sum(1 for x in items if x.get("passed")) / max(len(items), 1)

    rows: List[Dict[str, Any]] = []
    for (alias, fam, tier, lvl), items in sorted(groups.items()):
        n = len(items)
        pass_rate = sum(1 for x in items if x.get("passed")) / max(n, 1)
        delta_strip = pass_rate - l0_pass[alias] if alias in l0_pass else 0.0
        avg_tokens = sum(x.get("total_tokens", 0) for x in items) / max(n, 1)
        avg_cost = sum(x.get("estimated_cost_usd", 0.0) for x in items) / max(n, 1)
        avg_time = sum(x.get("elapsed_s", 0.0) for x in items) / max(n, 1)
        avg_tax = sum(x.get("harness_tax_ratio", 0.0) for x in items) / max(n, 1)
        avg_tools = sum(x.get("n_tools_exposed", 0) for x in items) / max(n, 1)
        emergent_total = sum(
            x.get("emergent_search_calls", 0)
            + x.get("emergent_batch_edit_calls", 0)
            + x.get("emergent_scratchpad_calls", 0)
            + x.get("emergent_output_budget_calls", 0)
            for x in items
        ) / max(n, 1)

        rows.append({
            "model_alias": alias,
            "family": fam,
            "tier": tier,
            "level": lvl,
            "n_tasks": n,
            "pass_rate": round(pass_rate * 100, 1),
            "delta_strip_pp": round(delta_strip * 100, 1),
            "n_tools": round(avg_tools, 1),
            "avg_tokens": round(avg_tokens, 1),
            "avg_cost_usd": round(avg_cost, 5),
            "avg_time_s": round(avg_time, 2),
            "harness_tax_pct": round(avg_tax * 100, 1),
            "emergent_ops_per_task": round(emergent_total, 2),
        })
    return rows


def render_markdown(rows: List[Dict[str, Any]]) -> str:
    headers = [
        "Model", "Family", "Tier", "Level", "N",
        "Pass (%)", "Δ_strip (pp)", "Tools", "Avg Tokens",
        "Cost ($)", "Time (s)", "Tax (%)", "Emergent/Task",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        sign = "+" if r["delta_strip_pp"] > 0 else ""
        lines.append(
            f"| {r['model_alias']} | {r['family']} | {r['tier']} | {r['level']} | {r['n_tasks']} "
            f"| {r['pass_rate']:.1f} | {sign}{r['delta_strip_pp']:.1f} | {r['n_tools']:.0f} "
            f"| {r['avg_tokens']:.0f} | {r['avg_cost_usd']:.4f} | {r['avg_time_s']:.1f} "
            f"| {r['harness_tax_pct']:.1f} | {r['emergent_ops_per_task']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def render_latex(rows: List[Dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Controlled Harness Stripping on DeepSeek Harness (\texttt{dsh}).}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & Level & Pass (\%) & $\Delta_{\text{strip}}$ & Tokens & Cost (\$) & Time (s) & Tax (\%) \\",
        r"\midrule",
    ]
    for r in rows:
        lvl = r["level"].replace("_", r"\_")
        m = r["model_alias"].replace("_", r"\_")
        sign = "+" if r["delta_strip_pp"] > 0 else ""
        lines.append(
            f"{m} & {lvl} & {r['pass_rate']:.1f} & {sign}{r['delta_strip_pp']:.1f} "
            f"& {r['avg_tokens']:.0f} & {r['avg_cost_usd']:.4f} & {r['avg_time_s']:.1f} & {r['harness_tax_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Towards Harness-Free runs")
    parser.add_argument("--runs-dir", type=Path, required=True)
    args = parser.parse_args()

    records = load_records(args.runs_dir)
    if not records:
        print(f"No metrics.json files found under {args.runs_dir}")
        return

    rows = summarize(records)
    md = render_markdown(rows)
    print(md)

    (args.runs_dir / "summary.md").write_text(md, encoding="utf-8")
    (args.runs_dir / "table_main.tex").write_text(render_latex(rows), encoding="utf-8")
    with (args.runs_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary.md, summary.csv, and table_main.tex to {args.runs_dir}")


if __name__ == "__main__":
    main()
