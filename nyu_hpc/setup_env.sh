#!/usr/bin/env bash
# One-time setup on NYU HPC Cloud Bursting (run inside OOD Terminal or Jupyter Terminal)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "=== [1/4] Checking cluster tools ==="
command -v sbatch && sbatch --version || echo "WARNING: sbatch not in PATH (run on OOD login/interactive node)"
command -v singularity && singularity --version || echo "WARNING: singularity not found (module load singularity if needed)"
mkdir -p logs sif_cache hf_cache

echo "=== [2/4] Installing uv + Harbor CLI ==="
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv tool install --upgrade harbor
harbor --version

echo "=== [3/4] Creating CUDA PyTorch + PEFT + vLLM virtual environment (.venv-cuda) ==="
if [ ! -d "$PROJECT_DIR/.venv-cuda" ]; then
  uv venv "$PROJECT_DIR/.venv-cuda" --python 3.12
fi
uv pip install --python "$PROJECT_DIR/.venv-cuda/bin/python" \
  torch transformers peft accelerate datasets safetensors \
  numpy scipy matplotlib pyyaml vllm

echo "=== [4/4] Verifying .env secrets ==="
if [ ! -f "$PROJECT_DIR/.env" ]; then
  echo ">>> ACTION REQUIRED: Create $PROJECT_DIR/.env with chmod 600 containing:"
  echo "DEEPSEEK_API_KEY=your_key_here"
else
  chmod 600 "$PROJECT_DIR/.env"
  echo "Found $PROJECT_DIR/.env (permissions locked to 600)."
fi

echo ""
echo "Setup complete! Next step:"
echo "  bash nyu_hpc/submit_all.sh"
