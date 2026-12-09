#!/bin/bash
#SBATCH --job-name=thf_pro_69
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=22G
#SBATCH --time=12:00:00
#SBATCH --output=logs/job2_pro_rest69_%j.out
#SBATCH --error=logs/job2_pro_rest69_%j.err

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs sif_cache

export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export SINGULARITY_CACHEDIR="$PROJECT_DIR/sif_cache/singularity_tmp"
export SINGULARITY_TMPDIR="/tmp/${USER}_sing_${SLURM_JOB_ID}"
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"

PY="$PROJECT_DIR/.venv-cuda/bin/python"
echo "=== [Job2] DeepSeek V4 Pro on remaining 69 TB2 tasks (Singularity, conc=5) ==="
"$PY" scripts/run_harbor_sweep.py \
  --dataset-path "$PROJECT_DIR/datasets/terminal-bench-2.0" \
  --tasks-file "$PROJECT_DIR/configs/tb2_rest69.txt" \
  --models deepseek-v4-pro \
  --levels L0_full,L2_no_prompt_rules,L4_shell_only,L5_near_free \
  --cloud-concurrent 5 \
  --env-type singularity \
  --singularity-cache-dir "$PROJECT_DIR/sif_cache" \
  --skip-existing \
  --run-name tb2_rest69_full

echo "=== [Job2] Running Trend & Infra Stop-Guard Audit ==="
"$PY" -m thf.deep_analysis \
  --runs-dir "$PROJECT_DIR/runs/tb2_core20_main" \
  --runs-dir "$PROJECT_DIR/runs/tb2_rest69_full" \
  --out "$PROJECT_DIR/runs/tb2_all89_deep_analysis.md" \
  --check-guard

rm -rf "$SINGULARITY_TMPDIR"
echo "=== [Job2] COMPLETED CLEANLY ==="
