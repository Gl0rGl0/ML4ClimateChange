#!/bin/bash
# train_models_cluster_gpu.sbatch - Addestramento GPU su NVIDIA Tesla T4
#SBATCH --job-name=ml4climate
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/ml4climate_%j.log
#SBATCH --error=logs/ml4climate_%j.log
set -e

cd "${SLURM_SUBMIT_DIR:-$HOME/cesari/ml4climate}"
mkdir -p logs images/early_warning
source ~/cesari/venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "job $SLURM_JOB_ID | $(hostname) | ${SLURM_CPUS_PER_TASK} cpu | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
date

TRAIN_SCRIPT="src/training/train_capitanata_models.py"
if [[ ! -f "$TRAIN_SCRIPT" ]]; then TRAIN_SCRIPT="train_capitanata_models.py"; fi
/usr/bin/time -v python -u "$TRAIN_SCRIPT" "$@"

date
