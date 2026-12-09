#!/bin/bash
#SBATCH --job-name=thf_qwen25c32b
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=logs/job3c_qwen25coder32b_a100x2_%j.out
#SBATCH --error=logs/job3c_qwen25coder32b_a100x2_%j.err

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
VLLM_MODEL="Qwen/Qwen2.5-Coder-32B-Instruct"
MODEL_ALIAS="qwen2.5-coder-32b-vllm"
VLLM_PORT=8000
export VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"

echo "=== [Job3c] Starting 2x A100 40GB vLLM (TP=2): ${VLLM_MODEL} ==="
"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$VLLM_MODEL" \
  --tensor-parallel-size 2 \
  --port "$VLLM_PORT" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  > "logs/vllm_${MODEL_ALIAS}_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$SINGULARITY_TMPDIR"' EXIT

for i in $(seq 1 180); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely!" >&2; tail -n 40 "logs/vllm_${MODEL_ALIAS}_${SLURM_JOB_ID}.log" >&2; exit 1
  fi
  if curl -s "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM TP=2 ready after $((i*3))s!"
    break
  fi
  sleep 3
done

echo "=== [Job3c] Running ${MODEL_ALIAS} on ALL 89 TB2 tasks (conc=6) ==="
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

echo "=== [Job3c] COMPLETED CLEANLY ==="
