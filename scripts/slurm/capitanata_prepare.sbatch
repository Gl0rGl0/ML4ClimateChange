#!/bin/bash
# Prepara una sola copia delle matrici comuni a tutti i modelli.
#SBATCH --job-name=cap-prepare
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/prepare_%j.log
#SBATCH --error=logs/prepare_%j.log
set -euo pipefail

: "${ML4CC_RUN_ROOT:?ML4CC_RUN_ROOT non definita}"
: "${ML4CC_DATA:?ML4CC_DATA non definita}"

cd "$ML4CC_RUN_ROOT"
source /home/dlstudenti/mldm/cesari/venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "job=$SLURM_JOB_ID host=$(hostname) stage=prepare start=$(date --iso-8601=seconds)"
PREP_SCRIPT="src/data/prepare_capitanata_benchmark.py"
if [[ ! -f "$PREP_SCRIPT" ]]; then PREP_SCRIPT="src/prepare_capitanata_benchmark.py"; fi
/usr/bin/time -v python -u "$PREP_SCRIPT" \
    --data "$ML4CC_DATA" \
    --output-dir prepared \
    --mode both \
    --sample-size 50000 \
    --train-end 2010 \
    --validation-end 2017
echo "job=$SLURM_JOB_ID stage=prepare end=$(date --iso-8601=seconds)"
