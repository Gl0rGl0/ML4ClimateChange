#!/bin/bash
# Fallback senza GRES: prepare -> reduced CPU -> full CPU.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "uso: $0 RUN_ROOT DATASET" >&2
    exit 2
fi

run_root="$(realpath "$1")"
dataset="$(realpath "$2")"
case "$run_root" in
    /home/dlstudenti/mldm/cesari/ml4climate/runs/*) ;;
    *)
        echo "RUN_ROOT fuori dall'area autorizzata del gruppo: $run_root" >&2
        exit 2
        ;;
esac
if [[ ! -d "$run_root/src" || ! -f "$dataset" ]]; then
    echo "src o dataset non trovato" >&2
    exit 2
fi

mkdir -p "$run_root/logs" "$run_root/results/reduced" "$run_root/results/full"
if [[ -d "$run_root/scripts/slurm" ]]; then
    script_root="$run_root/scripts/slurm"
elif [[ -d "$run_root/src/scripts/slurm" ]]; then
    script_root="$run_root/src/scripts/slurm"
else
    script_root="$run_root/src/code/heatwave"
fi
export_values="ALL,ML4CC_RUN_ROOT=$run_root,ML4CC_DATA=$dataset,ML4CC_GIT_REVISION=${ML4CC_GIT_REVISION:-unknown}"

prepare_job="$(sbatch --parsable --chdir="$run_root" --export="$export_values" \
    "$script_root/capitanata_prepare.sbatch")"
prepare_job="${prepare_job%%;*}"
reduced_job="$(sbatch --parsable --chdir="$run_root" --dependency="afterok:$prepare_job" \
    --export="$export_values" "$script_root/capitanata_reduced_cpu.sbatch")"
reduced_job="${reduced_job%%;*}"
full_job="$(sbatch --parsable --chdir="$run_root" --dependency="afterok:$reduced_job" \
    --export="$export_values" "$script_root/capitanata_full_cpu.sbatch")"
full_job="${full_job%%;*}"

echo "prepare_job=$prepare_job"
echo "reduced_cpu_job=$reduced_job dependency=afterok:$prepare_job"
echo "full_cpu_job=$full_job dependency=afterok:$reduced_job"
