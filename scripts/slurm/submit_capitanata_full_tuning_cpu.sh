#!/bin/bash
# Invia un full tuning isolato riusando i dati gia' preparati del gruppo.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "uso: $0 RUN_ROOT TUNING_TAG" >&2
    exit 2
fi

run_root="$(realpath "$1")"
tuning_tag="$2"
case "$run_root" in
    /home/dlstudenti/mldm/cesari/ml4climate/runs/*) ;;
    *)
        echo "RUN_ROOT fuori dall'area autorizzata del gruppo: $run_root" >&2
        exit 2
        ;;
esac
if [[ ! "$tuning_tag" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "TUNING_TAG non valido: usare soltanto lettere, numeri, _ e -" >&2
    exit 2
fi
if [[ ! -d "$run_root/src" || ! -f "$run_root/prepared/data_protocol.json" ]]; then
    echo "src o dati preparati non trovati" >&2
    exit 2
fi

output_relative="results/full_tuning_${tuning_tag}"
if [[ -e "$run_root/$output_relative" ]]; then
    echo "Rifiuto di sovrascrivere una directory di full tuning esistente" >&2
    exit 2
fi
mkdir -p "$run_root/logs" "$run_root/$output_relative"

if [[ -d "$run_root/scripts/slurm" ]]; then
    script_root="$run_root/scripts/slurm"
elif [[ -d "$run_root/src/scripts/slurm" ]]; then
    script_root="$run_root/src/scripts/slurm"
else
    script_root="$run_root/src/code/heatwave"
fi
export_values="ALL,ML4CC_RUN_ROOT=$run_root,ML4CC_GIT_REVISION=${ML4CC_GIT_REVISION:-unknown},ML4CC_FULL_TUNING_OUTPUT_DIR=$output_relative"

job_id="$(sbatch --parsable --chdir="$run_root" --export="$export_values" \
    "$script_root/capitanata_full_tuning_cpu.sbatch")"
job_id="${job_id%%;*}"

echo "full_tuning_cpu_job=$job_id output=$output_relative"
