#!/bin/bash
# Run ufficiale: train completo per i sei modelli scalabili, SVM esclusa.
#SBATCH --job-name=cap-full
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/full_%j.log
#SBATCH --error=logs/full_%j.log
set -euo pipefail

: "${ML4CC_RUN_ROOT:?ML4CC_RUN_ROOT non definita}"

cd "$ML4CC_RUN_ROOT"
source /home/dlstudenti/mldm/cesari/venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "job=$SLURM_JOB_ID host=$(hostname) stage=full start=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch privo di supporto CUDA"'
BENCH_SCRIPT="src/evaluation/run_capitanata_benchmark.py"
if [[ ! -f "$BENCH_SCRIPT" ]]; then BENCH_SCRIPT="src/run_capitanata_benchmark.py"; fi
/usr/bin/time -v python -u "$BENCH_SCRIPT" \
    --prepared-dir prepared \
    --output-dir results/full \
    --experiment full \
    --hyperparameters-from results/reduced/selected_hyperparameters.json \
    --max-epochs 15 \
    --patience 3 \
    --batch-size 4096 \
    --inference-batch-size 16384 \
    --num-workers 4 \
    --bootstrap 1000
echo "job=$SLURM_JOB_ID stage=full end=$(date --iso-8601=seconds)"
