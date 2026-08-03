#!/bin/bash
# train_models_cluster.sbatch - Addestramento dei 5 Modelli ML del corso + PyTorch LSTM sul cluster UNIBS
#SBATCH --job-name=hw-train-models
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/train_models_%j.log
#SBATCH --error=logs/train_models_%j.log
set -e

cd "${SLURM_SUBMIT_DIR:-$HOME/cesari/ml4climate}"
mkdir -p logs images/early_warning
source ~/cesari/venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "job $SLURM_JOB_ID | $(hostname) | ${SLURM_CPUS_PER_TASK} cpu | ${SLURM_MEM_PER_NODE}M"
date

/usr/bin/time -v python -u train_capitanata_models.py "$@"

date
