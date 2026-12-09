"""Publication-grade statistical & mechanistic analyzer for Towards Harness-Free.

Computes NeurIPS-ready metrics across one or more Harbor sweep directories:
  - Main Model × Ablation summary with exact paired McNemar p-values vs L0_full
  - Paired Win/Loss task concordance (Both Pass / Rescued / Regressed / Both Fail)
  - Tool Schema Utilization Rate (distinct tools used / tools exposed)
  - Difficulty (easy/medium/hard) & Horizon (<15 / 15-30 / >30 steps) stratification
  - Failure Mode Migration matrix (pass / wrong_solution / timeout / transport_err)
  - Automatic Trend & Infrastructure Stop-Guard audit (--check-guard)
"""
from __future__ import annotations

import argparse
import json
import math
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test p-value for discordant pairs (b=L0_only, c=Alt_only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided binomial tail P(X <= k) * 2 under p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def load_task_metadata(dataset_dir: Path) -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    if not dataset_dir.exists():
        return meta
    for p in dataset_dir.glob("*/task.toml"):
        try:
            d = tomllib.loads(p.read_text(encoding="utf-8", errors="ignore"))
            m = d.get("metadata") or {}
            instr = (p.parent / "instruction.md").read_text(encoding="utf-8", errors="ignore") if (p.parent / "instruction.md").exists() else ""
            has_img = any(w in instr.lower() for w in [".png", ".jpg", ".jpeg", "screenshot", "image of"])
            meta[p.parent.name] = {
                "category": str(m.get("category", "unknown")),
                "difficulty": str(m.get("difficulty", "unknown")),
                "multimodal": "yes" if has_img else "no",
            }
        except Exception:
            continue
    return meta


def load_all_trials(run_dirs: List[Path], task_meta: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    """Load deduplicated trial records (keyed by model_alias, ablation_level, task_id)."""
    by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for root in run_dirs:
        if not root.exists():
            continue
        for rp in sorted(root.rglob("result.json")):
            try:
                res = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "task_name" not in res:
                continue
            td = rp.parent
            mp = td / "metrics.json"
            if not mp.exists():
                continue
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue

            exc_type = (res.get("exception_info") or {}).get("exception_type")
            m["exception_type"] = exc_type
            tname = str(res["task_name"])
            m["task_id"] = tname
            tm = task_meta.get(tname, {})
            m["category"] = tm.get("category", "unknown")
            m["difficulty"] = tm.get("difficulty", "unknown")
            m["multimodal"] = tm.get("multimodal", "no")

            # Refine failure mode using Harbor exception_type
            if m.get("passed") is True:
                m["failure_mode"] = "pass"
            elif exc_type == "AgentTimeoutError":
                m["failure_mode"] = "timeout"
            elif exc_type == "NonZeroAgentExitCodeError":
                m["failure_mode"] = "transport_or_exit_err"
            elif exc_type == "RuntimeError":
                m["failure_mode"] = "infra_docker_err"
            else:
                m["failure_mode"] = "wrong_solution"

            tc = m.get("tool_counts") or {}
            n_exp = max(int(m.get("n_tools_exposed") or 0), 1)
            m["n_distinct_tools_used"] = len([k for k, v in tc.items() if v > 0])
            m["tool_utilization"] = m["n_distinct_tools_used"] / n_exp
            m["bash_share"] = (tc.get("bash", 0) / max(int(m.get("n_tool_calls") or 0), 1))

            key = (str(m["model_alias"]), str(m["ablation_level"]), tname)
            # Prefer non-infra-error records if merging multiple dirs
            prev = by_key.get(key)
            if prev is None or (prev.get("failure_mode") == "infra_docker_err" and m["failure_mode"] != "infra_docker_err"):
                by_key[key] = m
    return list(by_key.values())


def generate_report(records: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Build comprehensive Markdown report + list of any stop-guard warnings."""
    warnings: List[str] = []
    by_ml: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_ml[(r["model_alias"], r["ablation_level"])][r["task_id"]] = r

    models = sorted({m for m, _ in by_ml.keys()})
    level_order = [
        "L0_full", "L1_no_orchestration", "L2_no_prompt_rules", "L3_no_memory_mgmt",
        "L4_shell_only", "L5_near_free",
        "LOO_no_orchestration", "LOO_no_prompt_rules", "LOO_no_memory_mgmt", "LOO_shell_only",
    ]

    lines: List[str] = [
        "# Towards Harness-Free — Deep Statistical & Mechanistic Analysis",
        "",
        f"Total deduplicated verified trials analyzed: **{len(records)}**",
        "",
        "## 1. Main Results & Paired Concordance vs. `L0_full`",
        "",
        "| Model | Level | N | Pass (%) | Δ vs L0 | Paired (Win/Loss) | McNemar p | Avg Tok | Cost ($) | Time (s) | Tool Util | Bash % | Tax (%) | Emergent |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in models:
        l0_map = by_ml.get((m, "L0_full"), {})
        l0_rate = sum(1 for x in l0_map.values() if x.get("passed")) / max(len(l0_map), 1) if l0_map else 0.0
        levels_present = [l for l in level_order if (m, l) in by_ml]
        for l in levels_present:
            tmap = by_ml[(m, l)]
            items = list(tmap.values())
            n = len(items)
            n_pass = sum(1 for x in items if x.get("passed"))
            rate = n_pass / max(n, 1)
            delta = (rate - l0_rate) * 100.0 if l0_map else 0.0

            # Stop-guard checks
            n_infra = sum(1 for x in items if x.get("failure_mode") == "infra_docker_err")
            if n >= 5 and (n_infra / n) > 0.15:
                warnings.append(f"[INFRA STOP-GUARD] {m} | {l}: {n_infra}/{n} ({100*n_infra/n:.0f}%) infra_docker_err!")

            # Paired McNemar against L0 on shared tasks
            shared = sorted(set(l0_map.keys()) & set(tmap.keys()))
            l0_only = sum(1 for t in shared if l0_map[t].get("passed") and not tmap[t].get("passed"))
            alt_only = sum(1 for t in shared if not l0_map[t].get("passed") and tmap[t].get("passed"))
            pval = exact_mcnemar_p(l0_only, alt_only) if l != "L0_full" else 1.0

            avg_tok = sum(int(x.get("total_tokens") or 0) for x in items) / max(n, 1)
            tot_cost = sum(float(x.get("estimated_cost_usd") or 0.0) for x in items)
            avg_t = sum(float(x.get("elapsed_s") or 0.0) for x in items) / max(n, 1)
            avg_util = sum(float(x.get("tool_utilization") or 0.0) for x in items) / max(n, 1) * 100.0
            avg_bash = sum(float(x.get("bash_share") or 0.0) for x in items) / max(n, 1) * 100.0
            avg_tax = sum(float(x.get("harness_tax_ratio") or 0.0) for x in items) / max(n, 1) * 100.0
            avg_emg = sum(
                int(x.get("emergent_search_calls") or 0)
                + int(x.get("emergent_batch_edit_calls") or 0)
                + int(x.get("emergent_scratchpad_calls") or 0)
                + int(x.get("emergent_output_budget_calls") or 0)
                for x in items
            ) / max(n, 1)

            dsign = "+" if delta > 0 else ""
            paired_str = "—" if l == "L0_full" else f"+{alt_only}/-{l0_only}"
            p_str = "—" if l == "L0_full" else f"{pval:.3f}"
            lines.append(
                f"| `{m}` | `{l}` | {n} | {n_pass}/{n} ({rate*100:.1f}%) | {dsign}{delta:.1f}pp | {paired_str} | {p_str} "
                f"| {avg_tok:,.0f} | ${tot_cost:.3f} | {avg_t:.1f} | {avg_util:.1f}% | {avg_bash:.1f}% | {avg_tax:.1f}% | {avg_emg:.1f} |"
            )

    # Section 2: Failure Mode Migration Matrix
    lines.extend([
        "",
        "## 2. Failure Mode Migration Matrix",
        "",
        "| Model | Level | Pass | Wrong Solution | Timeout | Transport/Exit Err | Infra Docker Err |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in models:
        for l in level_order:
            if (m, l) not in by_ml:
                continue
            cnt = Counter(x["failure_mode"] for x in by_ml[(m, l)].values())
            lines.append(
                f"| `{m}` | `{l}` | {cnt['pass']} | {cnt['wrong_solution']} | {cnt['timeout']} "
                f"| {cnt['transport_or_exit_err']} | {cnt['infra_docker_err']} |"
            )

    # Section 3: Difficulty Stratification (Easy / Medium / Hard)
    lines.extend([
        "",
        "## 3. Difficulty Stratification (Pass % by Task Difficulty)",
        "",
        "| Model | Level | Easy | Medium | Hard |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for m in models:
        for l in ["L0_full", "L2_no_prompt_rules", "L4_shell_only", "L5_near_free"]:
            if (m, l) not in by_ml:
                continue
            items = list(by_ml[(m, l)].values())
            cells = []
            for diff in ("easy", "medium", "hard"):
                sub = [x for x in items if x.get("difficulty") == diff]
                if not sub:
                    cells.append("—")
                else:
                    p = sum(1 for x in sub if x.get("passed"))
                    cells.append(f"{p}/{len(sub)} ({100*p/len(sub):.0f}%)")
            lines.append(f"| `{m}` | `{l}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    # Section 4: Horizon Stratification (based on L0 step count per task)
    lines.extend([
        "",
        "## 4. Horizon Stratification (Short <15 / Medium 15–30 / Long >30 steps at L0)",
        "",
        "| Model | Level | Short (<15) Pass / Tok | Medium (15–30) Pass / Tok | Long (>30) Pass / Tok |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for m in models:
        l0_map = by_ml.get((m, "L0_full"), {})
        if not l0_map:
            continue
        horizon_bucket = {}
        for tid, rec in l0_map.items():
            st = int(rec.get("n_steps") or 0)
            horizon_bucket[tid] = "short" if st < 15 else ("medium" if st <= 30 else "long")
        for l in ["L0_full", "L2_no_prompt_rules", "L4_shell_only", "L5_near_free"]:
            if (m, l) not in by_ml:
                continue
            tmap = by_ml[(m, l)]
            cells = []
            for b in ("short", "medium", "long"):
                sub = [tmap[t] for t, hb in horizon_bucket.items() if hb == b and t in tmap]
                if not sub:
                    cells.append("—")
                else:
                    p = sum(1 for x in sub if x.get("passed"))
                    at = sum(int(x.get("total_tokens") or 0) for x in sub) / len(sub)
                    cells.append(f"{p}/{len(sub)} ({100*p/len(sub):.0f}%) · {at/1000:.0f}K")
            lines.append(f"| `{m}` | `{l}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    # Section 5: Modality Stratification (Text/Code vs Multimodal)
    has_mm = any(r.get("multimodal") == "yes" for r in records)
    if has_mm:
        lines.extend([
            "",
            "## 5. Modality Stratification (Text/Code vs. Multimodal Tasks)",
            "",
            "| Model | Level | All Tasks | Text/Code Only | Multimodal Only |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ])
        for m in models:
            for l in ["L0_full", "L2_no_prompt_rules", "L4_shell_only", "L5_near_free"]:
                if (m, l) not in by_ml:
                    continue
                items = list(by_ml[(m, l)].values())
                txt = [x for x in items if x.get("multimodal") != "yes"]
                mm = [x for x in items if x.get("multimodal") == "yes"]
                def _fmt(sub: List[Dict[str, Any]]) -> str:
                    if not sub:
                        return "—"
                    p = sum(1 for x in sub if x.get("passed"))
                    return f"{p}/{len(sub)} ({100*p/len(sub):.1f}%)"
                lines.append(f"| `{m}` | `{l}` | {_fmt(items)} | {_fmt(txt)} | {_fmt(mm)} |")

    # Section 6: Per-Task Oracle Routing Upper Bound (across L0, L2, L4, L5)
    lines.extend([
        "",
        "## 6. Per-Task Oracle Routing Upper Bound (`L0`, `L2`, `L4`, `L5`)",
        "",
        "| Model | Shared N | Best Static | Oracle Pass | Oracle Δ vs L0 | Oracle Avg Tok (vs L0) | Oracle Cost (vs L0) | Oracle Picks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    core_modes = ["L0_full", "L2_no_prompt_rules", "L4_shell_only", "L5_near_free"]
    for m in models:
        present = [l for l in core_modes if (m, l) in by_ml]
        if len(present) < 2:
            continue
        shared_tasks = sorted(set.intersection(*(set(by_ml[(m, l)].keys()) for l in present)))
        if not shared_tasks:
            continue
        l0_items = [by_ml[(m, "L0_full")][t] for t in shared_tasks] if "L0_full" in present else []
        l0_pass = sum(1 for x in l0_items if x.get("passed"))
        l0_tok = sum(int(x.get("total_tokens") or 0) for x in l0_items) / max(len(l0_items), 1)
        l0_cost = sum(float(x.get("estimated_cost_usd") or 0.0) for x in l0_items)

        best_static_l = max(
            present,
            key=lambda l: (
                sum(1 for t in shared_tasks if by_ml[(m, l)][t].get("passed")),
                -sum(int(by_ml[(m, l)][t].get("total_tokens") or 0) for t in shared_tasks),
            ),
        )
        bs_pass = sum(1 for t in shared_tasks if by_ml[(m, best_static_l)][t].get("passed"))

        ora_pass = 0
        ora_tok = 0
        ora_cost = 0.0
        picks: Counter[str] = Counter()
        for t in shared_tasks:
            cands = [(l, by_ml[(m, l)][t]) for l in present]
            passing = [(l, r) for l, r in cands if r.get("passed")]
            pool = passing if passing else cands
            # Pick cheapest passing mode (tie-break by tokens, then latency)
            best_l, best_r = min(
                pool,
                key=lambda kv: (
                    float(kv[1].get("estimated_cost_usd") or 0.0),
                    int(kv[1].get("total_tokens") or 0),
                    float(kv[1].get("elapsed_s") or 0.0),
                ),
            )
            if best_r.get("passed"):
                ora_pass += 1
            ora_tok += int(best_r.get("total_tokens") or 0)
            ora_cost += float(best_r.get("estimated_cost_usd") or 0.0)
            picks[best_l] += 1

        n = len(shared_tasks)
        ora_avg_tok = ora_tok / n
        tok_red = (1.0 - ora_avg_tok / max(l0_tok, 1.0)) * 100.0 if l0_tok else 0.0
        cost_red = (1.0 - ora_cost / max(l0_cost, 1e-9)) * 100.0 if l0_cost else 0.0
        ora_delta = (ora_pass - l0_pass) / n * 100.0 if l0_items else 0.0
        pick_str = ", ".join(f"{k.split('_')[0]}:{v}" for k, v in picks.most_common())
        lines.append(
            f"| `{m}` | {n} | `{best_static_l}` ({100*bs_pass/n:.1f}%) | {ora_pass}/{n} ({100*ora_pass/n:.1f}%) "
            f"| +{ora_delta:.1f}pp | {ora_avg_tok:,.0f} (-{tok_red:.0f}%) | ${ora_cost:.3f} (-{cost_red:.0f}%) | {pick_str} |"
        )

    if warnings:
        lines.extend(["", "## STOP-GUARD WARNINGS", ""])
        for w in warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n", warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep statistical analysis for Towards Harness-Free")
    parser.add_argument("--runs-dir", type=Path, action="append", required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets" / "terminal-bench-2.0",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check-guard", action="store_true")
    args = parser.parse_args()

    tmeta = load_task_metadata(args.dataset_dir)
    records = load_all_trials(args.runs_dir, tmeta)
    report, warnings = generate_report(records)
    print(report)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"Saved deep analysis to {args.out}")
    if args.check_guard and warnings:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
