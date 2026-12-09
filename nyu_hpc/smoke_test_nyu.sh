#!/usr/bin/env bash
# 2-minute single-task Singularity + dsh + DeepSeek API smoke test on NYU HPC
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
mkdir -p logs sif_cache

echo "Running 1-task Singularity smoke test on NYU interactive partition..."
srun \
  --account=csci_ga_3033_125-2026fa \
  --partition=interactive \
  --cpus-per-task=4 \
  --mem=8G \
  --time=00:20:00 \
  bash -lc "
    set -euo pipefail
    export PATH=\"\$HOME/.local/bin:\$PATH\"
    export PYTHONPATH=\"$PROJECT_DIR/src:\${PYTHONPATH:-}\"
    export SINGULARITY_CACHEDIR=\"$PROJECT_DIR/sif_cache/singularity_tmp\"
    mkdir -p \"\$SINGULARITY_CACHEDIR\"
    python3 \"$PROJECT_DIR/scripts/run_harbor_sweep.py\" \
      --dataset-path \"$PROJECT_DIR/datasets/terminal-bench-2.0\" \
      --include-task sanitize-git-repo \
      --models deepseek-v4-flash \
      --levels L2_no_prompt_rules \
      --cloud-concurrent 1 \
      --env-type singularity \
      --singularity-cache-dir \"$PROJECT_DIR/sif_cache\" \
      --run-name smoke_nyu_singularity
  "
echo "Smoke test finished! Check runs/smoke_nyu_singularity/summary.md"
