# Running "Towards Harness-Free" on NYU HPC Cloud Bursting

Cluster Account: `csci_ga_3033_125-2026fa` (300 GPU hours + CPU quota)
Portal: `https://ood.burst.hpc.nyu.edu/` (NYU VPN required off-campus)

## Partition Allocation Strategy (Zero Wasted GPU Hours!)
| Job | Script | Partition | Resource | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Job 1** | `nyu_hpc/job1_flash_rest69.sbatch` | `n2c48m24` | CPU-only (0 GPU-hr) | DeepSeek V4 Flash × 69 TB2 tasks × L0/L2/L4/L5 (`--env singularity`, conc=8) |
| **Job 2** | `nyu_hpc/job2_pro_rest69.sbatch` | `n2c48m24` | CPU-only (0 GPU-hr) | DeepSeek V4 Pro × 69 TB2 tasks × L0/L2/L4/L5 (`--env singularity`, conc=8) |
| **Job 3** | `nyu_hpc/job3_qwen_vllm_a100.sbatch` | `c12m85-a100-1` | 1× A100 40GB | vLLM `Qwen3-8B` × Core-20 TB2 (conc=4 keeps GPU >70% busy, avoids 20-min idle shutdown) |
| **Job 4a** | `nyu_hpc/job4a_train_router_a100.sbatch` | `c12m85-a100-1` | 1× A100 40GB | Full 89-task Router Dataset + CUDA LoRA SFT + Exact `AA-GRPO` (`Qwen2.5-1.5B` & `Qwen3-1.7B`) + GPU routing inference (`--route-only`) |
| **Job 4b** | `nyu_hpc/job4b_live_deepseek_cpu.sbatch` | `n2c48m24` | CPU-only (0 GPU-hr) | Live End-to-End Routed DeepSeek V4 Pro & Flash Execution (`--env singularity`, conc=8) + Full-89 Deep Analysis & NeurIPS Figures |

> **Why this avoids GCP's 20-minute idle GPU auto-shutdown**: All cloud-API DeepSeek sweeps run on CPU-only `n2c48m24` nodes, while `c12m85-a100-1` is reserved strictly for dense GPU training (`train_sft_rl_cuda.py`) and 4-way concurrent vLLM serving.

---

## Step-by-Step Quickstart

### Step 1: Upload the Ready-Made Bundle (on your Mac or via OOD Files)
A clean, self-contained bundle `/Users/kape/towards-harness-free/thf_nyu_bundle.tar.gz` has already been created on your Mac (excludes `.venv-router` and `.env` secrets).

**Option A — Upload via OOD Web Browser (no SSH needed):**
1. Open `https://ood.burst.hpc.nyu.edu/` and log in with NYU NetID + Duo 2FA.
2. Open **Files → Home Directory** and upload `thf_nyu_bundle.tar.gz`.
3. Open **Clusters → Shell Access** (or launch a Jupyter session and open its Terminal).

**Option B — Upload via Torch DTN (`scp` with NYU 2FA):**
```bash
scp /Users/kape/towards-harness-free/thf_nyu_bundle.tar.gz <YOUR_NETID>@dtn.torch.hpc.nyu.edu:~/
# Then inside Cloud Bursting OOD Terminal:
scp -rp dtn.torch.hpc.nyu.edu:thf_nyu_bundle.tar.gz .
```

### Step 2: Unpack, Add `.env`, Setup & Submit (Inside OOD Terminal)
```bash
mkdir -p ~/towards-harness-free
tar -xzf thf_nyu_bundle.tar.gz -C ~/towards-harness-free
cd ~/towards-harness-free

# Copy your DeepSeek API key securely (chmod 600)
cat > .env << 'EOF'
DEEPSEEK_API_KEY=PASTE_YOUR_KEY_HERE
EOF
chmod 600 .env

# One-time setup (installs uv, harbor, .venv-cuda with torch/peft/vllm)
bash nyu_hpc/setup_env.sh

# Smoke test 1 task on Singularity first (optional, takes ~2 min in interactive node):
# srun --account=csci_ga_3033_125-2026fa --partition=interactive --cpus-per-task=4 --mem=8G --time=00:20:00 \
#   python3 scripts/run_harbor_sweep.py --dataset-path datasets/terminal-bench-2.0 --include-task chess-best-move \
#   --models deepseek-v4-flash --levels L0_full --cloud-concurrent 1 --env-type singularity --singularity-cache-dir sif_cache --run-name smoke_nyu

# Submit full pipeline DAG (Job1 + Job2 + Job3 in parallel, Job4 auto-runs after Job1 & Job2!)
bash nyu_hpc/submit_all.sh
```

### Step 3: Monitor Progress & Pull Results Back
```bash
squeue -u $USER
python3 scripts/status.py runs/tb2_core20_main
python3 scripts/status.py runs/tb2_rest69_full
```
When Job 4 completes, download `runs/tb2_all89_deep_analysis.md`, `router_exp/`, `paper_figures/full89_final/`, and `runs/live_routed_*` back to your Mac for final paper writing!
