#!/bin/bash
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=g2-standard-24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:2
#SBATCH --mem=88G
#SBATCH --time=12:00:00
#SBATCH --output=logs/l4x2_%x_%j.out
#SBATCH --error=logs/l4x2_%x_%j.err

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs sif_cache hf_cache

export HF_HOME="$PROJECT_DIR/hf_cache"
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export SINGULARITY_CACHEDIR="$PROJECT_DIR/sif_cache/singularity_tmp"
export SINGULARITY_TMPDIR="/tmp/${USER}_sing_${SLURM_JOB_ID}"
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"

PY="$PROJECT_DIR/.venv-cuda/bin/python"
VLLM_MODEL="${THF_VLLM_MODEL:?Must set THF_VLLM_MODEL}"
MODEL_ALIAS="${THF_MODEL_ALIAS:?Must set THF_MODEL_ALIAS}"
VLLM_PORT=8000
export VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"

echo "=== [L4x2] Node=$(hostname) | Starting 2x NVIDIA L4 48GB vLLM (TP=2): ${VLLM_MODEL} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$VLLM_MODEL" \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --port "$VLLM_PORT" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 65536 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  > "logs/vllm_${MODEL_ALIAS}_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$SINGULARITY_TMPDIR"' EXIT

for i in $(seq 1 180); do
  if curl -s "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM L4x2 ready after $((i*3))s!"
    break
  fi
  sleep 3
done

echo "=== [L4x2] Running ${MODEL_ALIAS} on ALL 89 TB2 tasks (conc=6) ==="
"$PY" scripts/run_harbor_sweep.py \
  --dataset-path "$PROJECT_DIR/datasets/terminal-bench-2.0" \
  --tasks-file "$PROJECT_DIR/configs/tb2_all89.txt" \
  --models "$MODEL_ALIAS" \
  --levels L0_full,L2_no_prompt_rules,L4_shell_only,L5_near_free \
  --local-concurrent 6 \
  --env-type singularity \
  --singularity-cache-dir "$PROJECT_DIR/sif_cache" \
  --skip-existing \
  --run-name tb2_a100_open_models

echo "=== [L4x2] COMPLETED CLEANLY ==="
