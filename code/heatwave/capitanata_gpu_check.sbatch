#!/bin/bash
# Preflight rapido: fallisce prima dei run lunghi se PyTorch non vede la GPU.
#SBATCH --job-name=cap-gpu-check
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=logs/gpu_check_%j.log
#SBATCH --error=logs/gpu_check_%j.log
set -euo pipefail

: "${ML4CC_RUN_ROOT:?ML4CC_RUN_ROOT non definita}"

cd "$ML4CC_RUN_ROOT"
source /home/dlstudenti/mldm/cesari/venv/bin/activate

nvidia-smi
python - <<'PY'
import torch

print("torch", torch.__version__)
print("torch CUDA runtime", torch.version.cuda)
print("CUDA disponibile", torch.cuda.is_available())
assert torch.cuda.is_available(), "PyTorch e' installato senza supporto CUDA"
device = torch.device("cuda")
x = torch.arange(1024, dtype=torch.float32, device=device)
print("GPU", torch.cuda.get_device_name(0))
print("smoke sum", float(x.sum().cpu()))
PY
