#!/bin/bash
# Tuning validation-only dei sei modelli scalabili sul train completo.
#SBATCH --job-name=cap-full-tune
#SBATCH --partition=batch
#SBATCH --time=47:30:00
#SBATCH --cpus-per-task=40
#SBATCH --mem=64G
#SBATCH --output=logs/full_tuning_cpu_%j.log
#SBATCH --error=logs/full_tuning_cpu_%j.log
set -euo pipefail

: "${ML4CC_RUN_ROOT:?ML4CC_RUN_ROOT non definita}"
full_tuning_output="${ML4CC_FULL_TUNING_OUTPUT_DIR:-results/full_tuning}"

cd "$ML4CC_RUN_ROOT"
source /home/dlstudenti/mldm/cesari/venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "job=$SLURM_JOB_ID host=$(hostname) stage=full_tuning_cpu start=$(date --iso-8601=seconds)"
python -c 'import torch; print("torch", torch.__version__, "threads", torch.get_num_threads())'
/usr/bin/time -v python -u src/run_capitanata_benchmark.py \
    --prepared-dir prepared \
    --output-dir "$full_tuning_output" \
    --experiment full_tuning \
    --max-epochs 15 \
    --patience 3 \
    --batch-size 4096 \
    --inference-batch-size 16384 \
    --num-workers 8 \
    --bootstrap 1000
echo "job=$SLURM_JOB_ID stage=full_tuning_cpu end=$(date --iso-8601=seconds)"
