#!/bin/bash
#SBATCH --job-name=thf_qwen32b
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=logs/job3b_qwen32b_a100x2_%j.out
#SBATCH --error=logs/job3b_qwen32b_a100x2_%j.err

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs sif_cache hf_cache

export HF_HOME="$PROJECT_DIR/hf_cache"
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export VLLM_CACHE_ROOT="/tmp/${USER}_vllm_cache_${SLURM_JOB_ID}"
export SINGULARITY_CACHEDIR="$PROJECT_DIR/sif_cache/singularity_tmp"
export SINGULARITY_TMPDIR="/tmp/${USER}_sing_${SLURM_JOB_ID}"
mkdir -p "$VLLM_CACHE_ROOT" "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"

PY="$PROJECT_DIR/.venv-cuda/bin/python"
VLLM_MODEL="${THF_VLLM_MODEL:-Qwen/Qwen3-32B}"
MODEL_ALIAS="${THF_MODEL_ALIAS:-qwen3-32b-vllm}"
VLLM_PORT=8000
export VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"

VLLM_PID=""
cleanup() {
  local rc=$?
  echo "=== [Job3b] Exiting rc=$rc at $(date -u) ===" >&2
  [ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null || true
  rm -rf "$SINGULARITY_TMPDIR" "$VLLM_CACHE_ROOT"
}
trap cleanup EXIT

echo "=== [Job3b] Node=$(hostname) | Starting 2x A100 40GB vLLM (TP=2): ${VLLM_MODEL} ==="
"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$VLLM_MODEL" \
  --tensor-parallel-size 2 \
  --port "$VLLM_PORT" \
  --enforce-eager \
  --gpu-memory-utilization 0.94 \
  --max-model-len 32768 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  > "logs/vllm_${MODEL_ALIAS}_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

for i in $(seq 1 240); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely!" >&2
    tail -n 50 "logs/vllm_${MODEL_ALIAS}_${SLURM_JOB_ID}.log" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM TP=2 ready after $((i*3))s!"
    break
  fi
  sleep 3
done

echo "=== [Job3b] Running ${MODEL_ALIAS} on ALL 89 TB2 tasks (conc=6) ==="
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

echo "=== [Job3b] Running P1 Leave-One-Out Causal Attribution on Core-20 ==="
"$PY" scripts/run_harbor_sweep.py \
  --dataset-path "$PROJECT_DIR/datasets/terminal-bench-2.0" \
  --tasks-file "$PROJECT_DIR/configs/tb2_core20.txt" \
  --models "$MODEL_ALIAS" \
  --levels LOO_no_orchestration,LOO_no_prompt_rules,LOO_no_memory_mgmt,LOO_shell_only \
  --local-concurrent 6 \
  --env-type singularity \
  --singularity-cache-dir "$PROJECT_DIR/sif_cache" \
  --skip-existing \
  --run-name tb2_a100_open_models

echo "=== [Job3b] COMPLETED CLEANLY ==="
