# Towards Harness-Free: Capability Boundaries and Verifiable RL Routing for Agent Harnesses

**NYU CSCI-GA 3033 (RL for Foundation Models) — Final Project**  
**Author:** Xinkai Yuan (`xy2537@nyu.edu`)

Empirical dissection and verifiable RL routing framework investigating the capability boundary between foundation models and agent harnesses across all **89/89 tasks of Terminal-Bench 2.0 (`terminal-bench@2.0`)**, spanning **1,112 deduplicated ablation trials** over five foundation models plus **50 live end-to-end routed DeepSeek executions** (**1,162 total runs**).

- **Final NeurIPS LaTeX Paper (8 pages + 1 page References):** [`paper/latex/main.pdf`](paper/latex/main.pdf) ([`main.tex`](paper/latex/main.tex), [`neurips_2025.sty`](paper/latex/neurips_2025.sty), [`references.bib`](paper/latex/references.bib))
- **4-Minute Presentation Deck & Script:** [`presentation/towards_harness_free_slides.pdf`](presentation/towards_harness_free_slides.pdf) · [`presentation/SPEAKER_SCRIPT_4MIN_AND_QA.md`](presentation/SPEAKER_SCRIPT_4MIN_AND_QA.md)
- **Full 1,112-Trial Statistical Breakdown:** [`runs/tb2_all89_deep_analysis.md`](runs/tb2_all89_deep_analysis.md)

---

## 1. Package Installation

### Option A — Lightweight CPU Environment (Reproduce All Tables & Figures in <10s)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Option B — Full GPU Training Environment (CUDA A100 for LoRA SFT + Exact `AA-GRPO`)

```bash
pip install torch>=2.4.0 transformers>=4.51.0 peft>=0.13.0 accelerate>=1.0.0 datasets>=3.0.0 bitsandbytes>=0.44.0
```

*(For full Terminal-Bench 2.0 containerized sweeps, also install `harbor` and DeepSeek Harness `dsh`, and configure API keys via `cp .env.example .env`.)*

---

## 2. Fast Reproduction of Reported Tables & Figures (<10 Seconds, Offline CPU)

To verify every router scaling table (`Table 4`), live DeepSeek verification summary (`Table 5`), and regenerate all 6 vector PDF + 300-DPI PNG figures (`Fig 1–Fig 6`) directly from the bundled evaluation artifacts:

```bash
python3 scripts/reproduce_results.py
```

Expected output confirms:
- Champion **`Qwen3-4B SFT + Exact AA-GRPO`** (`λ=0.15`): **66.7% pass rate** (`+7.6 pp` over `L0` & SFT), **0.5236 reward**, **748,621 avg tokens (`-20.4%`)**, **$3.84 cost (`-11.7%`)**, **292.7s avg time (`-16.7%`)**, **37.9% Oracle match**.
- Real **Live `DeepSeek-V4-Pro`** (`N=25` unseen tasks): **44.0% pass (`+4.0 pp`)**, **895,463 tokens (`-15.6%`)**, **$2.8052 cost (`-18.5%`)**, **372.7s latency (`-11.9%`)**.
- All 6 figures regenerated in `paper_figures/full89_final/fig{0..5}_*.{pdf,png}`.

---

## 3. Full End-to-End Reproduction (From Scratch on Cloud / NYU HPC)

1. **Configure API keys** (never committed):
   ```bash
   cp .env.example .env
   # Set DEEPSEEK_API_KEY in .env
   bash scripts/verify_patches.sh
   ```

2. **Run Progressive & Leave-One-Out Terminal-Bench 2.0 Sweeps** (see [`nyu_hpc/`](nyu_hpc/) for Slurm scripts):
   ```bash
   python3 scripts/run_harbor_sweep.py \
     --models deepseek-v4-pro,deepseek-v4.1-flash \
     --levels L0_full,L2_no_prompt_rules,L4_shell_only,L5_near_free \
     --tasks-file configs/tb2_all89.txt
   ```

3. **Run Deduplicated Statistical & Mechanistic Analysis** (generates `runs/tb2_all89_deep_analysis.md`):
   ```bash
   python3 -m thf.deep_analysis --runs-dir runs/ --out runs/tb2_all89_deep_analysis.md
   ```

4. **Build Strictly Leak-Free Task-ID Split (`54 train / 10 valid / 25 test`)**:
   ```bash
   python3 -m thf.router.dataset --runs-dir runs/ --out-dir router_exp/data_full89
   ```

5. **Train `HarnessRouter` (LoRA SFT + Exact All-Action Verifiable GRPO on CUDA GPU)**:
   ```bash
   # Accuracy-First regime (λ=0.15: 0.08 cost / 0.04 tok / 0.03 time)
   python3 -m thf.router.train_sft_rl_cuda \
     --model Qwen/Qwen3-4B \
     --data-dir router_exp/data_full89 \
     --out-dir router_exp/accfirst_qwen3_4b \
     --lambda-cost 0.08 --lambda-tok 0.04 --lambda-time 0.03
   ```

6. **Run Real Live End-to-End DeepSeek Verification (`N=25` Unseen Tasks)**:
   ```bash
   python3 -m thf.router.eval_live_deepseek \
     --decisions runs/live_routed_pro_qwen3_4b_aagrpo/routing_decisions.json \
     --executor deepseek-v4-pro \
     --out-dir runs/live_routed_pro_repro
   ```

7. **Compile NeurIPS LaTeX Paper**:
   ```bash
   cd paper/latex && tectonic main.tex   # or pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```

---

## 4. Repository Structure

```text
├── README.md                                 # Installation & reproduction guide
├── requirements.txt / pyproject.toml         # Python dependencies & package metadata
├── scripts/
│   ├── reproduce_results.py                  # 1-command offline verification of tables & all 6 figures
│   ├── render_pipeline_figure.py             # Generates Page-1 architecture diagram (Fig 1)
│   ├── render_final_neurips_figures.py       # Generates empirical figures (Fig 2–Fig 6)
│   ├── run_harbor_sweep.py                   # Multi-level Terminal-Bench 2.0 sweep runner
│   └── verify_patches.sh                     # Validates dsh ablation overlays
├── src/thf/
│   ├── harbor_dsh_agent.py                   # Harbor container agent adapter for dsh
│   ├── nyu_singularity_env.py                # Rootless Singularity/Harbor runtime for NYU HPC
│   ├── deep_analysis.py                      # McNemar tests, mechanistic schema tax, & Oracle bounds
│   ├── trajectory_parser.py                  # Tool utilization & emergent self-scaffolding metrics
│   └── router/
│       ├── dataset.py                        # Zero-leakage task-ID split builder
│       ├── train_sft_rl_cuda.py              # CUDA LoRA SFT + Exact All-Action Verifiable GRPO
│       └── eval_live_deepseek.py             # Real live end-to-end routed DeepSeek evaluation
├── configs/                                  # L0–L5 & LOO dsh patches, model registry, 89 task IDs
├── nyu_hpc/                                  # Slurm sbatch scripts for NYU HPC Cloud Bursting
├── router_exp/                               # Verified 10-model dual-Pareto router evaluation outputs
├── runs/                                     # Verified full-89 analysis + live DeepSeek JSON summaries
├── paper_figures/full89_final/               # All 6 publication-grade PDF + PNG figures
├── paper/latex/                              # Official 8-page NeurIPS LaTeX source & compiled PDF
└── presentation/                             # 4-minute 16:9 slide deck + timed speaker script & Q&A
```

![HarnessRouter Architecture Pipeline](paper_figures/full89_final/fig0_architecture_pipeline.png)
