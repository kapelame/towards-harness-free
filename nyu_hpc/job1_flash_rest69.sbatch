#!/bin/bash
#SBATCH --job-name=thf_flash_69
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=22G
#SBATCH --time=08:00:00
#SBATCH --output=logs/job1_flash_rest69_%j.out
#SBATCH --error=logs/job1_flash_rest69_%j.err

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
echo "=== [Job1] DeepSeek-V4.1-Flash (deepseek-flash) on ALL 89 TB2 tasks (OFF-PEAK UTC 16:30-00:30, conc=6) ==="
"$PY" scripts/run_harbor_sweep.py \
  --dataset-path "$PROJECT_DIR/datasets/terminal-bench-2.0" \
  --tasks-file "$PROJECT_DIR/configs/tb2_all89.txt" \
  --models deepseek-v4.1-flash \
  --levels L0_full,L2_no_prompt_rules,L4_shell_only,L5_near_free \
  --cloud-concurrent 6 \
  --env-type singularity \
  --singularity-cache-dir "$PROJECT_DIR/sif_cache" \
  --skip-existing \
  --run-name tb2_all89_v41flash

echo "=== [Job1] Running Trend & Infra Stop-Guard Audit ==="
"$PY" -m thf.deep_analysis \
  --runs-dir "$PROJECT_DIR/runs/tb2_all89_v41flash" \
  --out "$PROJECT_DIR/runs/tb2_all89_v41flash_audit.md" \
  --check-guard

rm -rf "$SINGULARITY_TMPDIR"
echo "=== [Job1] COMPLETED CLEANLY ==="
