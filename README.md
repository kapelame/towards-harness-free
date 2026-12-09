# Towards Harness-Free: Empirical Capability Boundaries, Mechanistic Tax, and Verifiable RL Routing for Agent Harnesses

Empirical study and RL routing framework investigating the capability boundary between foundation models and agent harnesses on the full **89/89 Terminal-Bench 2.0 (`terminal-bench@2.0`)** benchmark (**1,112 deduplicated ablation trials** across 5 foundation models + **50 live end-to-end routed DeepSeek executions** = **1,162 total runs**).

- **Official NeurIPS LaTeX Paper (PDF & Source)**: [`paper/latex/main.pdf`](paper/latex/main.pdf) ([`main.tex`](paper/latex/main.tex), [`neurips_2025.sty`](paper/latex/neurips_2025.sty), [`references.bib`](paper/latex/references.bib) — Overleaf-ready!)
- **Full Research Report (Markdown)**: [`FINAL_RESEARCH_REPORT.md`](FINAL_RESEARCH_REPORT.md)
- **Full 1,112-Trial Statistical Breakdown**: [`runs/tb2_all89_deep_analysis.md`](runs/tb2_all89_deep_analysis.md)

---

## Headline Findings

1. **18.0 pp Opposite-Sign Full-89 Phase Transition**: Removing identical 3 KB prompt rules (`L0_full → L2_no_prompt_rules`) boosts `DeepSeek-V4-Pro` by **+7.9 pp** (`44.9% → 52.8%`, Paired `+9/-2`, McNemar `p = 0.065`, `-54s` latency, `+10.0 pp` on `>30`-step long-horizon tasks) while degrading `DeepSeek-V4.1-Flash` by **-10.1 pp** (`61.8% → 51.7%`, `p = 0.093`). No single static harness is globally optimal.
2. **86%+ Unused Schema Tax & Emergent Self-Scaffolding**: Frontier models invoke only **11.3%–13.9%** of 22 exposed tools under `L0_full` (`79.6%–86.4%` raw `bash`). Stripping specialized tools (`L4_shell_only`) triggers monotonic emergent shell self-scaffolding across all 5 models (up to `1.93×` on `Qwen3-Coder-30B-AWQ`).
3. **The Irreducible Harness Floor is Transport Retry Plumbing**: Stripping retries (`maxRetries: 0` at `L5_near_free`) causes **44 unretried `dsh: TRANSPORT` crashes** on `V4.1-Flash` (`50.6% → 24.7%`) and **21** on `V4-Pro`—yet `V4-Pro` at `L5` still beats `L0_full` (`46.1%` vs. `44.9%`) at `-26%` tokens and `-30%` cost.
4. **HarnessRouter (`SFT + Exact AA-GRPO`) Strict Pareto Dominance**: Across a strictly leak-free `54/10/25` task split (`N = 66` unseen pairs) and 5 router scales (`0.5B → 7B`), our champion **`Qwen3-4B SFT + Exact AA-GRPO`** achieves **66.7% pass rate** (`+7.6 pp` vs. `L0` & SFT, `+6.1 pp` vs. best static), **-20.4% tokens**, **-11.7% cost**, and **-16.7% wall-clock time**.
5. **Real Live End-to-End DeepSeek Verification (Zero Simulation)**: Running Champion `Qwen3-4B AA-GRPO` live in front of `DeepSeek-V4-Pro` on 25 unseen test tasks delivers **strict live Pareto dominance on every metric**: **44.0% pass (`+4.0 pp`)**, **-15.6% tokens**, **-18.5% API cost**, and **-11.9% wall-clock time**.

![HarnessRouter Architecture Pipeline](paper_figures/full89_final/fig0_architecture_pipeline.png)
![The Harness-Free Phase Transition](paper_figures/full89_final/fig1_phase_transition.png)
![Accuracy-Efficiency Pareto Frontier](paper_figures/full89_final/fig4_router_pareto.png)
![Router Scaling Law & Live End-to-End Verification](paper_figures/full89_final/fig5_router_scaling_and_live.png)

---

## Repository Structure

```text
├── configs/
│   ├── dsh/ablations/            # L0–L5 progressive & LOO_x surgical dsh harness overlays
│   ├── dsh/providers.patch.yml   # Multi-provider & vLLM/Ollama routing config (env-var keys only)
│   ├── models.yaml               # Model registry
│   └── tb2_{all89,core20,rest69}.txt
├── src/thf/
│   ├── harbor_dsh_agent.py       # Harbor container agent adapter for DeepSeek Harness (dsh)
│   ├── nyu_singularity_env.py    # Rootless Singularity/Harbor runtime for NYU HPC Cloud Bursting
│   ├── deep_analysis.py          # Deduplicated statistical, McNemar, mechanistic, & Oracle analysis
│   ├── trajectory_parser.py      # Tool utilization, schema tax, and emergent scaffolding metrics
│   └── router/
│       ├── dataset.py            # Strictly leak-free task-ID split builder
│       ├── train_sft_rl_cuda.py  # CUDA A100 LoRA SFT + Exact All-Action Verifiable GRPO (AA-GRPO)
│       └── eval_live_deepseek.py # Real live end-to-end routed DeepSeek cloud execution
├── scripts/
│   ├── run_harbor_sweep.py       # Multi-level Terminal-Bench 2.0 sweep runner
│   └── render_final_neurips_figures.py
├── nyu_hpc/                      # Slurm batch scripts for NYU HPC Cloud Bursting (A100 / L4 / CPU)
├── router_exp/                   # 10-model dual-Pareto (λ=0.15 & λ=0.50) evaluation reports
├── paper_figures/full89_final/   # Publication-grade PDF + 300-DPI PNG figures (Fig 1–5)
├── paper/                        # NeurIPS-style Typst source & compiled PDF
└── FINAL_RESEARCH_REPORT.md      # Full Markdown report
```

## Quickstart

```bash
# 1. Configure API keys (never committed)
cp .env.example .env

# 2. Verify dsh ablation patches
bash scripts/verify_patches.sh

# 3. Run Harbor sweep on Terminal-Bench 2.0
python3 scripts/run_harbor_sweep.py \
  --models deepseek-v4-pro \
  --levels L0_full,L2_no_prompt_rules,L4_shell_only,L5_near_free \
  --tasks-file configs/tb2_core20.txt

# 4. Train HarnessRouter (LoRA SFT + Exact AA-GRPO on CUDA GPU)
python3 -m thf.router.train_sft_rl_cuda \
  --model Qwen/Qwen3-4B \
  --data-dir router_exp/data_full89 \
  --out-dir router_exp/accfirst_qwen3_4b

# 5. Re-render all 5 publication figures & compile Typst PDF
python3 scripts/render_final_neurips_figures.py
typst compile --root . paper/towards_harness_free_paper.typ paper/towards_harness_free_paper.pdf
```
