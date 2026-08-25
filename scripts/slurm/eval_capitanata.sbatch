#!/bin/bash
# honest_eval.py sui dati Capitanata. Pipeline scikit-learn: CPU-only, nessuna GPU richiesta.
# Uso: sbatch code/heatwave/eval_capitanata.sbatch [opzioni di honest_eval.py]
#SBATCH --job-name=hw-eval
#SBATCH --partition=batch
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/eval_%j.log
#SBATCH --error=logs/eval_%j.log
set -e
cd "${SLURM_SUBMIT_DIR:-$HOME/cesari/ml4climate}"
mkdir -p logs images/early_warning
source ~/cesari/venv/bin/activate

# Thread BLAS limitati ai core allocati (senza, openblas ne apre uno per core fisico).
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "job $SLURM_JOB_ID | $(hostname) | ${SLURM_CPUS_PER_TASK} cpu | ${SLURM_MEM_PER_NODE}M"
date
# `time -v` riporta tempo e picco di memoria a fine job (l'accounting SLURM e' disattivo):
# servono a tarare --mem e --time delle esecuzioni successive.
EVAL_SCRIPT="src/evaluation/honest_eval.py"
if [[ ! -f "$EVAL_SCRIPT" ]]; then EVAL_SCRIPT="honest_eval.py"; fi
/usr/bin/time -v python -u "$EVAL_SCRIPT" "$@"
date
