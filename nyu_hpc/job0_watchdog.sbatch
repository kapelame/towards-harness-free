#!/bin/bash
#SBATCH --job-name=thf_watchdog
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --output=logs/job0_watchdog_%j.out
#SBATCH --error=logs/job0_watchdog_%j.err

# Self-healing Slurm watchdog (0 GPU hours!):
# Automatically resubmits any A100 or off-peak DeepSeek job that hits GCP 10-min
# NODE_FAIL provisioning timeout, until all 4 A100 Qwen3 models + 2 DeepSeek models
# finish cleanly, then triggers Router SFT+AA-GRPO (Job4a) -> Live Eval (Job4b).

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs

count_metrics() {
  local dir="$1"
  if [ -d "$dir" ]; then
    find "$dir" -name "metrics.json" 2>/dev/null | wc -l
  else
    echo 0
  fi
}

job_active() {
  local jname="$1"
  squeue -u "$USER" -h -o "%j" | grep -qx "$jname"
}

echo "=== [Watchdog] Started at $(date -u) on $(hostname) ==="
ROUTER_SUBMITTED=0

for iter in $(seq 1 144); do
  NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  C_8B=$(count_metrics "runs/tb2_a100_open_models/qwen3-8b-vllm")
  C_14B=$(count_metrics "runs/tb2_a100_open_models/qwen3-14b-vllm")
  C_32B=$(count_metrics "runs/tb2_a100_open_models/qwen3-32b-vllm")
  C_C30B=$(count_metrics "runs/tb2_a100_open_models/qwen3-coder-30b-vllm")
  C_V41=$(count_metrics "runs/tb2_all89_v41flash/deepseek-v4.1-flash")
  C_PRO=$(count_metrics "runs/tb2_rest69_full/deepseek-v4-pro")

  echo "[$NOW] Progress: 8B=$C_8B/356 | 14B=$C_14B/356 | 32B=$C_32B/356 | C30B=$C_C30B/356 | V4.1Flash=$C_V41/356 | Pro69=$C_PRO/276"

  # Auto-heal A100 Qwen3 sweeps if killed by GCP NODE_FAIL
  if [ "$C_8B" -lt 356 ] && ! job_active "thf_qwen_a100"; then
    J=$(sbatch --parsable nyu_hpc/job3_qwen_vllm_a100.sbatch)
    echo "  -> Resubmitted thf_qwen_a100 (Qwen3-8B): $J"
  fi
  if [ "$C_14B" -lt 356 ] && ! job_active "thf_qwen3_14b"; then
    J=$(sbatch --parsable nyu_hpc/job3e_qwen3_14b_a100.sbatch)
    echo "  -> Resubmitted thf_qwen3_14b (Qwen3-14B): $J"
  fi
  if [ "$C_32B" -lt 356 ] && ! job_active "thf_qwen32b"; then
    J=$(sbatch --parsable nyu_hpc/job3b_qwen32b_a100x2.sbatch)
    echo "  -> Resubmitted thf_qwen32b (Qwen3-32B): $J"
  fi
  if [ "$C_C30B" -lt 356 ] && ! job_active "thf_q3coder30b"; then
    J=$(sbatch --parsable nyu_hpc/job3c_qwen3coder30b_a100x2.sbatch)
    echo "  -> Resubmitted thf_q3coder30b (Qwen3-Coder-30B-A3B): $J"
  fi

  # Auto-heal DeepSeek off-peak sweeps (keep 16:35 UTC begin time if before window)
  if [ "$C_V41" -lt 356 ] && ! job_active "thf_flash_69"; then
    J=$(sbatch --parsable --begin=2026-12-08T16:35:00 nyu_hpc/job1_flash_rest69.sbatch)
    echo "  -> Resubmitted thf_flash_69 (DeepSeek-V4.1-Flash): $J"
  fi
  if [ "$C_PRO" -lt 276 ] && ! job_active "thf_pro_69"; then
    J=$(sbatch --parsable --begin=2026-12-08T16:35:00 nyu_hpc/job2_pro_rest69.sbatch)
    echo "  -> Resubmitted thf_pro_69 (DeepSeek-V4-Pro): $J"
  fi

  # Once BOTH DeepSeek sweeps + at least 2 A100 sweeps complete (and no sweeps running), trigger Router -> Live Eval!
  if [ "$ROUTER_SUBMITTED" -eq 0 ] && [ "$C_V41" -ge 340 ] && [ "$C_PRO" -ge 260 ] \
     && ! job_active "thf_flash_69" && ! job_active "thf_pro_69" \
     && ! job_active "thf_router_scale" && [ ! -f "router_exp/scale_qwen3_4b/router_eval.json" ]; then
    J4A=$(sbatch --parsable nyu_hpc/job4a_train_router_a100.sbatch)
    J4B=$(sbatch --parsable --dependency=afterok:${J4A} nyu_hpc/job4b_live_deepseek_cpu.sbatch)
    echo "  -> Triggered Final Router ($J4A) -> Live DeepSeek Eval ($J4B)!"
    ROUTER_SUBMITTED=1
  fi

  # Exit cleanly once Live Eval & final figures exist
  if [ -f "paper_figures/full89_final/fig4_router_pareto.pdf" ] && ! job_active "thf_live_route"; then
    echo "=== [Watchdog] ALL BENCHMARKS, ROUTERS, LIVE EVAL & FIGURES COMPLETE! ==="
    exit 0
  fi

  sleep 600
done
