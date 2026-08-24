#!/bin/bash
# Benchmark secondario: 50.000 righe comuni, inclusa SVM RBF.
#SBATCH --job-name=cap-reduced
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/reduced_%j.log
#SBATCH --error=logs/reduced_%j.log
set -euo pipefail

: "${ML4CC_RUN_ROOT:?ML4CC_RUN_ROOT non definita}"

cd "$ML4CC_RUN_ROOT"
source /home/dlstudenti/mldm/cesari/venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "job=$SLURM_JOB_ID host=$(hostname) stage=reduced start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch privo di supporto CUDA"'
/usr/bin/time -v python -u src/run_capitanata_benchmark.py \
    --prepared-dir prepared \
    --output-dir results/reduced \
    --experiment reduced \
    --max-epochs 15 \
    --patience 3 \
    --batch-size 4096 \
    --inference-batch-size 16384 \
    --num-workers 4
echo "job=$SLURM_JOB_ID stage=reduced end=$(date --iso-8601=seconds)"
