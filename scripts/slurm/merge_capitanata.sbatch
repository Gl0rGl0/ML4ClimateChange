#!/bin/bash
# Merge dei file CDS Capitanata in un solo NetCDF (job breve, CPU-only).
# Uso: sbatch code/heatwave/merge_capitanata.sbatch [opzioni di merge_capitanata.py]
#SBATCH --job-name=hw-merge
#SBATCH --partition=debug
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/merge_%j.log
#SBATCH --error=logs/merge_%j.log
set -e
cd "${SLURM_SUBMIT_DIR:-$HOME/cesari/ml4climate}"
mkdir -p logs
source ~/cesari/venv/bin/activate
MERGE_SCRIPT="src/data/merge_capitanata.py"
if [[ ! -f "$MERGE_SCRIPT" ]]; then MERGE_SCRIPT="code/heatwave/merge_capitanata.py"; fi
python -u "$MERGE_SCRIPT" "$@"
