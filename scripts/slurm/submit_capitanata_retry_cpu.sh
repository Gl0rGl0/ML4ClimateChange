#!/bin/bash
# Riparte dai dati gia' preparati, salvando reduced e full in directory nuove.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "uso: $0 RUN_ROOT RETRY_TAG" >&2
    exit 2
fi

run_root="$(realpath "$1")"
retry_tag="$2"
case "$run_root" in
    /home/dlstudenti/mldm/cesari/ml4climate/runs/*) ;;
    *)
        echo "RUN_ROOT fuori dall'area autorizzata del gruppo: $run_root" >&2
        exit 2
        ;;
esac
if [[ ! "$retry_tag" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "RETRY_TAG non valido: usare soltanto lettere, numeri, _ e -" >&2
    exit 2
fi
if [[ ! -d "$run_root/src" || ! -f "$run_root/prepared/data_protocol.json" ]]; then
    echo "src o dati preparati non trovati" >&2
    exit 2
fi

reduced_relative="results/reduced_${retry_tag}"
full_relative="results/full_${retry_tag}"
if [[ -e "$run_root/$reduced_relative" || -e "$run_root/$full_relative" ]]; then
    echo "Rifiuto di sovrascrivere una directory di retry esistente" >&2
    exit 2
fi
mkdir -p "$run_root/logs" "$run_root/$reduced_relative" "$run_root/$full_relative"

if [[ -d "$run_root/scripts/slurm" ]]; then
    script_root="$run_root/scripts/slurm"
elif [[ -d "$run_root/src/scripts/slurm" ]]; then
    script_root="$run_root/src/scripts/slurm"
else
    script_root="$run_root/src/code/heatwave"
fi
export_values="ALL,ML4CC_RUN_ROOT=$run_root,ML4CC_GIT_REVISION=${ML4CC_GIT_REVISION:-unknown},ML4CC_REDUCED_OUTPUT_DIR=$reduced_relative,ML4CC_FULL_OUTPUT_DIR=$full_relative"

reduced_job="$(sbatch --parsable --chdir="$run_root" --export="$export_values" \
    "$script_root/capitanata_reduced_cpu.sbatch")"
reduced_job="${reduced_job%%;*}"
full_job="$(sbatch --parsable --chdir="$run_root" --dependency="afterok:$reduced_job" \
    --export="$export_values" "$script_root/capitanata_full_cpu.sbatch")"
full_job="${full_job%%;*}"

echo "reduced_cpu_job=$reduced_job output=$reduced_relative"
echo "full_cpu_job=$full_job dependency=afterok:$reduced_job output=$full_relative"
