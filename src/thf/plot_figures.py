"""Generate NeurIPS-ready publication figures (PDF + PNG) for Towards Harness-Free."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thf.deep_analysis import load_all_trials, load_task_metadata

# Clean NeurIPS-style typography & palette (colorblind-safe Okabe-Ito inspired)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

MODEL_STYLE = {
    "deepseek-v4-pro": {"label": "DeepSeek V4 Pro", "color": "#0072B2", "marker": "o"},
    "deepseek-v4-flash": {"label": "DeepSeek V4 Flash", "color": "#009E73", "marker": "s"},
    "qwen4-35b-a3b-local": {"label": "Qwen4-35B-A3B (Local)", "color": "#D55E00", "marker": "^"},
    "qwen3.5-9b-local": {"label": "Qwen3.5-9B (Local)", "color": "#CC79A7", "marker": "D"},
}

CORE_LEVELS = ["L0_full", "L2_no_prompt_rules", "L4_shell_only", "L5_near_free"]
CORE_SHORT = ["L0\nFull\n(22 tools)", "L2\nNo Rules/Orch\n(11 tools)", "L4\nShell-Only\n(1 tool)", "L5\nNear-Free\n(No retry)"]


def _group_by_ml(records: List[Dict[str, Any]]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    by_ml: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_ml[(r["model_alias"], r["ablation_level"])].append(r)
    return by_ml


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def plot_fig1_phase_transition(by_ml: Dict[Tuple[str, str], List[Dict[str, Any]]], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(CORE_LEVELS))

    for m, st in MODEL_STYLE.items():
        ys_pass, ys_tok_rel, xs = [], [], []
        l0_items = by_ml.get((m, "L0_full"), [])
        if len(l0_items) < 5:
            continue
        l0_tok = np.mean([int(r.get("total_tokens") or 0) for r in l0_items]) or 1.0
        for idx, lv in enumerate(CORE_LEVELS):
            items = by_ml.get((m, lv), [])
            if len(items) < 5:
                continue
            xs.append(idx)
            ys_pass.append(100.0 * sum(1 for r in items if r.get("passed")) / len(items))
            avg_tok = np.mean([int(r.get("total_tokens") or 0) for r in items])
            ys_tok_rel.append(100.0 * avg_tok / l0_tok)
        if not xs:
            continue
        n_tag = len(l0_items)
        lbl = f"{st['label']} (n={n_tag})"
        ax1.plot(xs, ys_pass, marker=st["marker"], color=st["color"], linewidth=2.2, markersize=7, label=lbl)
        ax2.plot(xs, ys_tok_rel, marker=st["marker"], color=st["color"], linewidth=2.2, markersize=7, label=lbl)
        for xi, yp in zip(xs, ys_pass):
            ax1.annotate(f"{yp:.0f}%", (xi, yp), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8, color=st["color"], fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(CORE_SHORT, fontsize=8.5)
    ax1.set_ylabel("Task Pass Rate (%)")
    ax1.set_title("(a) Inverted-U Accuracy Phase Transition")
    ax1.set_ylim(45, 109)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.axhline(100.0, color="#666666", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(CORE_SHORT, fontsize=8.5)
    ax2.set_ylabel("Mean Tokens Relative to L0 (%)")
    ax2.set_title("(b) Token Footprint vs. Harness Complexity")
    ax2.set_ylim(30, 130)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("The Harness-Free Phase Transition on Terminal-Bench 2.0", fontsize=12, fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig1_phase_transition")


def plot_fig2_loo_attribution(by_ml: Dict[Tuple[str, str], List[Dict[str, Any]]], out_dir: Path) -> None:
    loo_levels = [
        ("LOO_no_orchestration", "-Orch\n(LOO)"),
        ("LOO_no_prompt_rules", "-Rules\n(LOO)"),
        ("LOO_no_memory_mgmt", "-Memory\n(LOO)"),
        ("LOO_shell_only", "Shell-Only\n(LOO)"),
        ("L2_no_prompt_rules", "-Orch & Rules\n(Joint L2)"),
    ]
    models = [m for m in ["deepseek-v4-pro", "deepseek-v4-flash"] if (m, "LOO_no_prompt_rules") in by_ml]
    if not models:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    x = np.arange(len(loo_levels))
    w = 0.36

    for mi, m in enumerate(models):
        st = MODEL_STYLE[m]
        l0 = by_ml[(m, "L0_full")]
        l0_pass = 100.0 * sum(1 for r in l0 if r.get("passed")) / len(l0)
        l0_tok = np.mean([int(r.get("total_tokens") or 0) for r in l0]) or 1.0

        d_pass, d_tok = [], []
        for lv, _ in loo_levels:
            items = by_ml.get((m, lv), [])
            if not items:
                d_pass.append(0.0)
                d_tok.append(0.0)
                continue
            p = 100.0 * sum(1 for r in items if r.get("passed")) / len(items)
            t = np.mean([int(r.get("total_tokens") or 0) for r in items])
            d_pass.append(p - l0_pass)
            d_tok.append(100.0 * (t - l0_tok) / l0_tok)

        offset = (mi - (len(models) - 1) / 2.0) * w
        b1 = ax1.bar(x + offset, d_pass, width=w, color=st["color"], label=st["label"], edgecolor="white")
        b2 = ax2.bar(x + offset, d_tok, width=w, color=st["color"], label=st["label"], edgecolor="white")
        for bar, val in zip(b1, d_pass):
            va = "bottom" if val >= 0 else "top"
            dy = 0.6 if val >= 0 else -0.6
            ax1.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.0f}", ha="center", va=va, fontsize=8, fontweight="bold")
        for bar, val in zip(b2, d_tok):
            va = "bottom" if val >= 0 else "top"
            dy = 1.5 if val >= 0 else -1.5
            ax2.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.0f}%", ha="center", va=va, fontsize=8)

    for ax, title, ylabel in [
        (ax1, "(a) Δ Pass Rate vs. L0_full (pp)", "Δ Pass Rate (percentage points)"),
        (ax2, "(b) Δ Mean Token Consumption vs. L0_full (%)", "Δ Tokens (%)"),
    ]:
        ax.axhline(0, color="#333333", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in loo_levels], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_ylim(-20, 16)
    ax2.set_ylim(-50, 75)
    ax1.legend(loc="lower right", fontsize=8.8)

    fig.suptitle("Causal Leave-One-Out Attribution: Prompt-Tool Coupling Asymmetry", fontsize=12, fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig2_loo_attribution")


def plot_fig3_mechanistic(by_ml: Dict[Tuple[str, str], List[Dict[str, Any]]], out_dir: Path) -> None:
    models = [m for m in MODEL_STYLE if len(by_ml.get((m, "L0_full"), [])) >= 5]
    if not models:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    # Left panel: Tool Utilization vs Bash Share at L0_full
    x = np.arange(len(models))
    w = 0.36
    utils, bashes = [], []
    for m in models:
        items = by_ml[(m, "L0_full")]
        utils.append(100.0 * np.mean([float(r.get("tool_utilization") or 0.0) for r in items]))
        bashes.append(100.0 * np.mean([float(r.get("bash_share") or 0.0) for r in items]))

    b1 = ax1.bar(x - w / 2, utils, width=w, color="#E69F00", label="Distinct Tool Utilization (% of 22)")
    b2 = ax1.bar(x + w / 2, bashes, width=w, color="#56B4E9", label="Raw Bash Share (% of tool calls)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_STYLE[m]["label"].replace(" (", "\n(") for m in models], fontsize=8.5)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Unused Tool Schema Tax at L0_full")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right panel: Aggregated Failure Mode Migration across L0, L2, L4, L5
    cats = ["pass", "wrong_solution", "timeout", "transport_or_exit_err"]
    cat_meta = {
        "pass": ("Pass", "#009E73"),
        "wrong_solution": ("Wrong Solution", "#F0E442"),
        "timeout": ("Timeout", "#E69F00"),
        "transport_or_exit_err": ("Transport / Crash", "#D55E00"),
    }
    lx = np.arange(len(CORE_LEVELS))
    bottoms = np.zeros(len(CORE_LEVELS))
    totals = []
    counts_by_lv = []
    for lv in CORE_LEVELS:
        all_lv = [r for m in models for r in by_ml.get((m, lv), [])]
        counts_by_lv.append(Counter(r["failure_mode"] for r in all_lv))
        totals.append(max(len(all_lv), 1))

    for c in cats:
        vals = [100.0 * counts_by_lv[i][c] / totals[i] for i in range(len(CORE_LEVELS))]
        lbl, col = cat_meta[c]
        ax2.bar(lx, vals, bottom=bottoms, width=0.55, color=col, label=lbl, edgecolor="white")
        for i, v in enumerate(vals):
            if v >= 5.5:
                ax2.text(lx[i], bottoms[i] + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8, fontweight="bold", color="#111111")
        bottoms += np.array(vals)

    ax2.set_xticks(lx)
    ax2.set_xticklabels(["L0\nFull", "L2\nNo Rules", "L4\nShell", "L5\nNear-Free"], fontsize=8.5)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Share of All Trials (%)")
    ax2.set_title("(b) Failure Mode Migration (Pooled Models)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8.2)

    fig.suptitle("Mechanistic Evidence: Schema Tax & The Irreducible Retry Kernel", fontsize=12, fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig3_mechanistic_tax")


def plot_fig4_router_pareto(router_eval_json: Optional[Path], out_dir: Path) -> None:
    if router_eval_json is None or not router_eval_json.exists():
        return
    data = json.loads(router_eval_json.read_text(encoding="utf-8"))
    summary = data.get("summary") or {}
    if not summary:
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    style_map = {
        "static_L0_full": ("Static L0 (Full)", "#777777", "o", 80),
        "static_L2_no_prompt_rules": ("Static L2 (No Rules)", "#56B4E9", "s", 80),
        "static_L4_shell_only": ("Static L4 (Shell-Only)", "#E69F00", "^", 80),
        "static_L5_near_free": ("Static L5 (Near-Free)", "#CC79A7", "v", 80),
        "zero_shot": ("Qwen-1.5B Zero-Shot", "#999999", "x", 95),
        "sft": ("Qwen-1.5B SFT Router", "#0072B2", "D", 105),
        "sft_grpo_rl": ("Qwen-1.5B SFT + GRPO RL", "#D55E00", "*", 220),
        "oracle": ("Oracle Upper Bound", "#009E73", "P", 130),
    }

    for k, (lbl, col, mk, sz) in style_map.items():
        if k not in summary:
            continue
        row = summary[k]
        tok_k = float(row.get("avg_tokens", 0)) / 1000.0
        acc = float(row.get("pass_rate_pct", 0))
        ax.scatter(tok_k, acc, color=col, marker=mk, s=sz, label=lbl, zorder=5, edgecolors="black" if mk in ("*", "P") else "none", linewidths=0.8)
        ax.annotate(lbl.replace("Qwen-1.5B ", ""), (tok_k, acc), textcoords="offset points", xytext=(7, 4), fontsize=8.2, color=col, fontweight="bold" if k in ("sft_grpo_rl", "oracle") else "normal")

    ax.set_xlabel("Mean Tokens per Task (Thousands, Lower is Better ←)")
    ax.set_ylabel("Held-Out Task Pass Rate (%, Higher is Better ↑)")
    ax.set_title("Accuracy–Efficiency Pareto Frontier: Learned Local Harness Router")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2)
    _save(fig, out_dir, "fig4_router_pareto")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeurIPS publication figures")
    parser.add_argument("--runs-dir", type=Path, action="append", required=True)
    root_dir = Path(__file__).resolve().parents[2]
    parser.add_argument("--dataset-dir", type=Path, default=root_dir / "datasets" / "terminal-bench-2.0")
    parser.add_argument("--router-eval", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=root_dir / "paper_figures")
    args = parser.parse_args()

    tmeta = load_task_metadata(args.dataset_dir)
    records = load_all_trials(args.runs_dir, tmeta)
    by_ml = _group_by_ml(records)

    plot_fig1_phase_transition(by_ml, args.out_dir)
    plot_fig2_loo_attribution(by_ml, args.out_dir)
    plot_fig3_mechanistic(by_ml, args.out_dir)
    plot_fig4_router_pareto(args.router_eval, args.out_dir)
    print(f"Generated publication figures in {args.out_dir}")


if __name__ == "__main__":
    main()
