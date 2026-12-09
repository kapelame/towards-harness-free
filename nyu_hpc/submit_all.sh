#!/usr/bin/env bash
# Submit FULL NYU HPC Cloud Bursting Matrix:
#   - 7x NVIDIA A100 40GB ($0 API!) start IMMEDIATELY
#   - DeepSeek-V4.1-Flash & DeepSeek-V4-Pro auto-start at DeepSeek OFF-PEAK (UTC 16:35)!
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p logs sif_cache hf_cache

if [ ! -f "$PROJECT_DIR/.env" ]; then
  echo "ERROR: $PROJECT_DIR/.env missing!"
  exit 1
fi

# DeepSeek off-peak discount window: UTC 16:30 - 00:30 (50%-75% off!)
OFFPEAK_BEGIN="${THF_OFFPEAK_BEGIN:-2026-12-08T16:35:00}"

echo "=== [NOW, $0 API] Submitting 5 Open-Weight A100 vLLM Jobs (7x NVIDIA A100 40GB!) ==="
J3A=$(sbatch --parsable nyu_hpc/job3_qwen_vllm_a100.sbatch)
echo "  Job3a (Qwen3-8B ALL-89, 1xA100):         $J3A"
J3D=$(sbatch --parsable nyu_hpc/job3d_qwen25c7b_a100.sbatch)
echo "  Job3d (Qwen2.5-Coder-7B ALL-89, 1xA100): $J3D"
J3E=$(sbatch --parsable nyu_hpc/job3e_qwen3_14b_a100.sbatch)
echo "  Job3e (Qwen3-14B ALL-89, 1xA100):        $J3E"
J3B=$(sbatch --parsable nyu_hpc/job3b_qwen32b_a100x2.sbatch)
echo "  Job3b (Qwen3-32B ALL-89+LOO, 2xA100):    $J3B"
J3C=$(sbatch --parsable nyu_hpc/job3c_qwen25coder32b_a100x2.sbatch)
echo "  Job3c (Qwen2.5-Coder-32B ALL-89, 2xA100):$J3C"

echo "=== [OFF-PEAK ${OFFPEAK_BEGIN} UTC] Submitting DeepSeek-V4.1-Flash & V4-Pro Sweeps ==="
J1=$(sbatch --parsable --begin="${OFFPEAK_BEGIN}" nyu_hpc/job1_flash_rest69.sbatch)
echo "  Job1  (DeepSeek-V4.1-Flash ALL-89):      $J1 (begins ${OFFPEAK_BEGIN} UTC)"
J2=$(sbatch --parsable --begin="${OFFPEAK_BEGIN}" nyu_hpc/job2_pro_rest69.sbatch)
echo "  Job2  (DeepSeek-V4-Pro rest69):          $J2 (begins ${OFFPEAK_BEGIN} UTC)"

echo "=== [AUTO-CHAINED] Submitting 5-Model Router Scaling (SFT + Exact AA-GRPO on A100) ==="
J4A=$(sbatch --parsable --dependency=afterany:${J1}:${J2}:${J3A}:${J3B}:${J3C}:${J3D}:${J3E} nyu_hpc/job4a_train_router_a100.sbatch)
echo "  Job4a (5-Model Router SFT+AA-GRPO A100): $J4A"

echo "=== [AUTO-CHAINED] Submitting Live DeepSeek Routed Eval + Final Figures ==="
J4B=$(sbatch --parsable --dependency=afterok:${J4A} nyu_hpc/job4b_live_deepseek_cpu.sbatch)
echo "  Job4b (Live Routed DeepSeek + Figures):  $J4B"

echo ""
echo "All 9 jobs queued! Check status with: squeue -u \$USER"
