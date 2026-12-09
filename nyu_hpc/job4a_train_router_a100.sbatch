#!/bin/bash
#SBATCH --job-name=thf_router_scale
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=logs/job4a_router_a100_%j.out
#SBATCH --error=logs/job4a_router_a100_%j.err

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs hf_cache router_exp paper_figures

export HF_HOME="$PROJECT_DIR/hf_cache"
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
PY="$PROJECT_DIR/.venv-cuda/bin/python"

echo "=== [1/6] Building Leakage-Free Full 89-Task Multi-Model Router Dataset ==="
"$PY" -m thf.router.dataset \
  --runs-dir "$PROJECT_DIR/runs/tb2_core20_main" \
  --runs-dir "$PROJECT_DIR/runs/tb2_rest69_full" \
  --runs-dir "$PROJECT_DIR/runs/tb2_all89_v41flash" \
  --runs-dir "$PROJECT_DIR/runs/tb2_a100_open_models" \
  --models deepseek-v4.1-flash,deepseek-v4-pro,qwen3-coder-30b-vllm,qwen3-32b-vllm,qwen3-14b-vllm,qwen3-8b-vllm \
  --out-dir "$PROJECT_DIR/router_exp/full89_allmodels_data" \
  --test-fraction 0.28

"$PY" -m thf.router.dataset \
  --runs-dir "$PROJECT_DIR/runs/tb2_core20_main" \
  --runs-dir "$PROJECT_DIR/runs/tb2_rest69_full" \
  --runs-dir "$PROJECT_DIR/runs/tb2_all89_v41flash" \
  --models deepseek-v4.1-flash,deepseek-v4-pro \
  --out-dir "$PROJECT_DIR/router_exp/full89_deepseek_data" \
  --test-fraction 0.28

echo "=== [2/6] Training 0.5B Router: Qwen2.5-0.5B-Instruct (SFT + Exact AA-GRPO) ==="
"$PY" -m thf.router.train_sft_rl_cuda \
  --data-dir "$PROJECT_DIR/router_exp/full89_allmodels_data" \
  --out-dir "$PROJECT_DIR/router_exp/scale_qwen25_0.5b" \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --model-tag Qwen2.5-0.5B \
  --sft-epochs 3 --sft-lr 1e-4 --rl-epochs 6 --rl-lr 2e-5

echo "=== [3/6] Training 1.5B Router: Qwen2.5-Coder-1.5B-Instruct (SFT + Exact AA-GRPO) ==="
"$PY" -m thf.router.train_sft_rl_cuda \
  --data-dir "$PROJECT_DIR/router_exp/full89_allmodels_data" \
  --out-dir "$PROJECT_DIR/router_exp/scale_qwen25_1.5b" \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --model-tag Qwen2.5-1.5B \
  --sft-epochs 3 --sft-lr 1e-4 --rl-epochs 6 --rl-lr 2e-5

echo "=== [4/6] Training 1.7B & 4B Routers: Qwen3-1.7B & Qwen3-4B (SFT + Exact AA-GRPO) ==="
"$PY" -m thf.router.train_sft_rl_cuda \
  --data-dir "$PROJECT_DIR/router_exp/full89_allmodels_data" \
  --out-dir "$PROJECT_DIR/router_exp/scale_qwen3_1.7b" \
  --model Qwen/Qwen3-1.7B \
  --model-tag Qwen3-1.7B \
  --sft-epochs 3 --sft-lr 1e-4 --rl-epochs 6 --rl-lr 2e-5

"$PY" -m thf.router.train_sft_rl_cuda \
  --data-dir "$PROJECT_DIR/router_exp/full89_allmodels_data" \
  --out-dir "$PROJECT_DIR/router_exp/scale_qwen3_4b" \
  --model Qwen/Qwen3-4B \
  --model-tag Qwen3-4B \
  --sft-epochs 3 --sft-lr 8e-5 --rl-epochs 6 --rl-lr 1.5e-5

echo "=== [5/6] Training 7B Router: Qwen2.5-Coder-7B-Instruct (SFT + Exact AA-GRPO) ==="
"$PY" -m thf.router.train_sft_rl_cuda \
  --data-dir "$PROJECT_DIR/router_exp/full89_allmodels_data" \
  --out-dir "$PROJECT_DIR/router_exp/scale_qwen25_7b" \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --model-tag Qwen2.5-7B \
  --sft-epochs 3 --sft-lr 6e-5 --rl-epochs 6 --rl-lr 1e-5

"$PY" -c '
import json, pathlib
meta = [json.loads(l) for l in pathlib.Path("router_exp/full89_deepseek_data/full_metadata.jsonl").read_text().splitlines() if l.strip()]
tids = sorted({x["task_id"] for x in meta if x["split"] == "test"})
pathlib.Path("router_exp/full89_deepseek_data/heldout_test_tasks.txt").write_text("\n".join(tids) + "\n")
print(f"Wrote {len(tids)} held-out test tasks for live DeepSeek execution.")
'

echo "=== [6/6] Fast GPU Routing Inference (--route-only) for Live DeepSeek V4 Pro & Flash ==="
"$PY" -m thf.router.eval_live_deepseek \
  --backend cuda \
  --base-model Qwen/Qwen3-4B \
  --adapter-path "$PROJECT_DIR/router_exp/scale_qwen3_4b/adapters_grpo" \
  --executor-model deepseek-v4-pro \
  --tasks-file "$PROJECT_DIR/router_exp/full89_deepseek_data/heldout_test_tasks.txt" \
  --run-name live_routed_pro_aa_grpo \
  --route-only

"$PY" -m thf.router.eval_live_deepseek \
  --backend cuda \
  --base-model Qwen/Qwen3-4B \
  --adapter-path "$PROJECT_DIR/router_exp/scale_qwen3_4b/adapters_grpo" \
  --executor-model deepseek-v4.1-flash \
  --tasks-file "$PROJECT_DIR/router_exp/full89_deepseek_data/heldout_test_tasks.txt" \
  --run-name live_routed_v41flash_aa_grpo \
  --route-only

echo "=== [Job4a] 5-MODEL ROUTER SCALING + ROUTING COMPLETE! ==="
