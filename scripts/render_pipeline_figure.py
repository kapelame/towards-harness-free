#!/usr/bin/env python3
"""Render Figure 1: Research-style architectural pipeline for Towards Harness-Free (NeurIPS Page 1)."""
from __future__ import annotations

import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper_figures" / "full89_final"
ART_DIR = Path(os.environ.get("THF_EXTRA_FIG_DIR", "")) if os.environ.get("THF_EXTRA_FIG_DIR") else None
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "figure.dpi": 220,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def box(ax, x, y, w, h, fc, ec, lw=1.35, ls="-", r=0.14, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.5, ls="-", rad=0.0, zorder=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.35))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # ── Stage 1: Input State x = (p, m) ─────────────────────────────────────
    box(ax, 0.15, 1.15, 1.95, 2.75, fc="#F8FAFC", ec="#64748B", lw=1.4, r=0.14, zorder=2)
    ax.text(1.125, 3.68, "1. Task & Executor", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(1.125, 3.43, r"State $x = (p, m)$", ha="center", va="center",
            fontsize=8.3, color="#475569", zorder=4)

    box(ax, 0.30, 2.38, 1.65, 0.82, fc="#FFFFFF", ec="#94A3B8", lw=1.1, r=0.10, zorder=3)
    ax.text(1.125, 2.94, "Task Prompt $p$", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(1.125, 2.63, "Terminal-Bench 2.0\n(89 Docker tasks)", ha="center", va="center",
            fontsize=7.3, color="#475569", zorder=4)

    box(ax, 0.30, 1.35, 1.65, 0.85, fc="#FFFFFF", ec="#94A3B8", lw=1.1, r=0.10, zorder=3)
    ax.text(1.125, 1.95, "Executor Model $m$", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(1.125, 1.60, "DS-V4-Pro · V4.1-Flash\nQwen4-35B · Qwen3-30B", ha="center", va="center",
            fontsize=7.0, color="#475569", zorder=4)

    # ── Stage 2: HarnessRouter (Qwen3-4B SFT + Exact AA-GRPO) ───────────────
    box(ax, 2.52, 0.92, 2.88, 3.18, fc="#FFF7ED", ec="#D97706", lw=1.6, ls="--", r=0.16, zorder=2)
    ax.text(3.96, 3.88, "2. HarnessRouter  " + r"$\pi_\theta(a \mid x)$", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#9A3412", zorder=4)
    ax.text(3.96, 3.63, "Compact Local Qwen3-4B (<1s latency)", ha="center", va="center",
            fontsize=7.1, color="#B45309", zorder=4)

    # Stage 2a: LoRA SFT
    box(ax, 2.70, 2.82, 2.52, 0.62, fc="#FFFFFF", ec="#F59E0B", lw=1.15, r=0.10, zorder=3)
    ax.text(3.96, 3.23, "Stage A: LoRA SFT Warm-Start", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(3.96, 2.99, "Oracle-best imitation (54 train tasks)", ha="center", va="center",
            fontsize=7.1, color="#475569", zorder=4)

    arrow(ax, 3.96, 2.80, 3.96, 2.54, color="#B45309", lw=1.35)

    # Stage 2b: Exact AA-GRPO
    box(ax, 2.70, 1.78, 2.52, 0.76, fc="#FFEDD5", ec="#EA580C", lw=1.3, r=0.10, zorder=3)
    ax.text(3.96, 2.33, "Stage B: Exact AA-GRPO", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#9A3412", zorder=4)
    ax.text(3.96, 2.01, "Exact log-probs over all G=4 actions\nZero-variance advantage + KL reg.", ha="center", va="center",
            fontsize=6.9, color="#7C2D12", zorder=4)

    arrow(ax, 3.96, 1.76, 3.96, 1.59, color="#B45309", lw=1.25)

    # Policy Distribution Mini-Bars
    box(ax, 2.70, 1.03, 2.52, 0.54, fc="#FFFFFF", ec="#FB923C", lw=1.0, r=0.08, zorder=3)
    ax.text(3.22, 1.30, r"$\pi_\theta(a|x)$", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#9A3412", zorder=4)
    bar_x = [3.68, 4.02, 4.36, 4.70]
    bar_h = [0.14, 0.34, 0.22, 0.08]
    bar_c = ["#64748B", "#0284C7", "#D97706", "#DB2777"]
    bar_l = ["L0", "L2", "L4", "L5"]
    for bx, bh, bc, bl in zip(bar_x, bar_h, bar_c, bar_l):
        ax.add_patch(Rectangle((bx, 1.16), 0.22, bh, facecolor=bc, edgecolor="none", zorder=4))
        ax.text(bx + 0.11, 1.09, bl, ha="center", va="center", fontsize=6.4, fontweight="bold", color="#334155", zorder=5)

    # Arrow Stage 1 -> Stage 2
    arrow(ax, 2.12, 2.52, 2.50, 2.52, color="#334155", lw=1.7)

    # ── Stage 3: Progressive dsh Harness Ladder ─────────────────────────────
    box(ax, 5.84, 0.92, 2.72, 3.18, fc="#F0F9FF", ec="#0284C7", lw=1.45, r=0.16, zorder=2)
    ax.text(7.20, 3.88, "3. Progressive dsh Ladder", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#075985", zorder=4)
    ax.text(7.20, 3.63, "Controlled Ablation Space  " + r"$\mathcal{A}$", ha="center", va="center",
            fontsize=7.8, color="#0369A1", zorder=4)

    tiers = [
        (3.00, "#E2E8F0", "#475569", "L0  Full Harness (22 tools)", "3KB rules · orch · mem · retry"),
        (2.36, "#E0F2FE", "#0284C7", "L2  No Rules/Orch (11 tools)", "Pro Peak: +7.9pp, -54s latency"),
        (1.72, "#FEF3C7", "#D97706", "L4  Shell-Only (1 bash tool)", "Emergent shell self-scaffolding"),
        (1.08, "#FCE7F3", "#DB2777", "L5  Near-Free (maxRetries=0)", "Isolates transport retry floor"),
    ]
    for ty, fc, ec, t1, t2 in tiers:
        box(ax, 5.99, ty, 2.42, 0.50, fc=fc, ec=ec, lw=1.15, r=0.08, zorder=3)
        ax.text(7.20, ty + 0.34, t1, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(7.20, ty + 0.14, t2, ha="center", va="center",
                fontsize=6.8, color="#334155", zorder=4)

    # Arrow Stage 2 -> Stage 3 (action selection a*)
    arrow(ax, 5.42, 2.52, 5.82, 2.52, color="#EA580C", lw=1.8)
    ax.text(5.62, 2.75, r"$a^*$", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#EA580C", zorder=6)

    # ── Stage 4: Containerized Execution & Live Verifier ────────────────────
    box(ax, 8.98, 0.92, 2.47, 3.18, fc="#ECFDF5", ec="#059669", lw=1.5, r=0.16, zorder=2)
    ax.text(10.215, 3.88, "4. Live Execution", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#065F46", zorder=4)
    ax.text(10.215, 3.63, "Harbor / Singularity Sandbox", ha="center", va="center",
            fontsize=7.6, color="#047857", zorder=4)

    box(ax, 9.13, 2.66, 2.17, 0.78, fc="#FFFFFF", ec="#10B981", lw=1.15, r=0.10, zorder=3)
    ax.text(10.215, 3.22, "Cloud / Local Agent", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(10.215, 2.91, "Executes dsh(a*) via m\nLogs tokens, cost, latency", ha="center", va="center",
            fontsize=7.0, color="#334155", zorder=4)

    arrow(ax, 10.215, 2.64, 10.215, 2.38, color="#059669", lw=1.35)

    box(ax, 9.13, 1.72, 2.17, 0.64, fc="#D1FAE5", ec="#059669", lw=1.15, r=0.10, zorder=3)
    ax.text(10.215, 2.17, "Verifiable Unit Tests", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#065F46", zorder=4)
    ax.text(10.215, 1.91, r"$R = \mathbb{I}[\mathrm{pass}] - \lambda_c\tilde{c} - \lambda_t\tilde{t} - \lambda_\tau\tilde{\tau}$",
            ha="center", va="center", fontsize=7.4, color="#064E3B", zorder=4)

    box(ax, 9.13, 1.05, 2.17, 0.54, fc="#065F46", ec="#064E3B", lw=1.1, r=0.08, zorder=3)
    ax.text(10.215, 1.40, "Live DS-V4-Pro Pareto Gain", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(10.215, 1.18, "+4.0pp · -15.6% Tok · -18.5% Cost", ha="center", va="center",
            fontsize=6.6, color="#A7F3D0", zorder=4)

    # Arrow Stage 3 -> Stage 4
    arrow(ax, 8.58, 2.52, 8.96, 2.52, color="#0284C7", lw=1.7)

    # ── Bottom Verifiable Offline Training Feedback Loop ────────────────────
    # Clean orthogonal dashed path from Stage 4 bottom back to Stage 2 bottom
    ax.plot([10.215, 10.215, 3.96, 3.96], [0.90, 0.34, 0.34, 0.88],
            color="#EA580C", lw=1.55, ls="--", zorder=3)
    arrow(ax, 3.96, 0.72, 3.96, 0.91, color="#EA580C", lw=1.55)
    box(ax, 4.18, 0.14, 5.80, 0.40, fc="#FFFBEB", ec="#D97706", lw=1.15, r=0.10, zorder=4)
    ax.text(7.08, 0.34, "Offline Training Signal: 1,112 Verified Trials  ·  Zero-Leakage 54/10/25 Split  ·  λ=0.15",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color="#9A3412", zorder=5)

    # Subtle top title bar
    ax.text(5.80, 4.24, "HarnessRouter Architecture: Dynamic Agent Harness Selection via Exact All-Action Verifiable GRPO",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color="#0F172A")

    fig.savefig(OUT_DIR / "fig0_architecture_pipeline.pdf")
    fig.savefig(OUT_DIR / "fig0_architecture_pipeline.png")
    if ART_DIR is not None and ART_DIR.exists():
        fig.savefig(ART_DIR / "fig0_architecture_pipeline.png")
    plt.close(fig)
    print("Saved fig0_architecture_pipeline.pdf & .png")


if __name__ == "__main__":
    main()
