#!/bin/bash
#SBATCH --job-name=thf_live_route
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --output=logs/job4b_live_deepseek_cpu_%j.out
#SBATCH --error=logs/job4b_live_deepseek_cpu_%j.err

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs sif_cache paper_figures

export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export SINGULARITY_CACHEDIR="$PROJECT_DIR/sif_cache/singularity_tmp"
export SINGULARITY_TMPDIR="/tmp/${USER}_sing_${SLURM_JOB_ID}"
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"
trap 'rm -rf "$SINGULARITY_TMPDIR"' EXIT

PY="$PROJECT_DIR/.venv-cuda/bin/python"

echo "=== [1/3] Live DeepSeek V4 Pro Execution under AA-GRPO Routed Modes ==="
"$PY" -m thf.router.eval_live_deepseek \
  --executor-model deepseek-v4-pro \
  --tasks-file "$PROJECT_DIR/router_exp/full89_deepseek_data/heldout_test_tasks.txt" \
  --decisions-file "$PROJECT_DIR/runs/live_routed_pro_aa_grpo/routing_decisions.json" \
  --run-name live_routed_pro_aa_grpo \
  --concurrent 5 \
  --env-type singularity \
  --singularity-cache-dir "$PROJECT_DIR/sif_cache"

echo "=== [2/3] Live DeepSeek-V4.1-Flash Execution under AA-GRPO Routed Modes ==="
"$PY" -m thf.router.eval_live_deepseek \
  --executor-model deepseek-v4.1-flash \
  --tasks-file "$PROJECT_DIR/router_exp/full89_deepseek_data/heldout_test_tasks.txt" \
  --decisions-file "$PROJECT_DIR/runs/live_routed_v41flash_aa_grpo/routing_decisions.json" \
  --run-name live_routed_v41flash_aa_grpo \
  --concurrent 5 \
  --env-type singularity \
  --singularity-cache-dir "$PROJECT_DIR/sif_cache"

echo "=== [3/3] Final Full-89 Deep Analysis & NeurIPS Publication Figures ==="
"$PY" -m thf.deep_analysis \
  --runs-dir "$PROJECT_DIR/runs/tb2_core20_main" \
  --runs-dir "$PROJECT_DIR/runs/tb2_rest69_full" \
  --runs-dir "$PROJECT_DIR/runs/tb2_all89_v41flash" \
  --runs-dir "$PROJECT_DIR/runs/tb2_a100_open_models" \
  --out "$PROJECT_DIR/runs/tb2_all89_deep_analysis.md"

"$PY" -m thf.plot_figures \
  --runs-dir "$PROJECT_DIR/runs/tb2_core20_main" \
  --runs-dir "$PROJECT_DIR/runs/tb2_rest69_full" \
  --runs-dir "$PROJECT_DIR/runs/tb2_all89_v41flash" \
  --runs-dir "$PROJECT_DIR/runs/tb2_a100_open_models" \
  --router-eval "$PROJECT_DIR/router_exp/scale_qwen3_4b/router_eval.json" \
  --out-dir "$PROJECT_DIR/paper_figures/full89_final"

echo "=== [Job4b] LIVE ROUTED DEEPSEEK EVAL & FIGURES COMPLETE! ==="
