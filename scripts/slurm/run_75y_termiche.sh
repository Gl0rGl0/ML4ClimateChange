#!/bin/zsh
# STADIO A della valutazione Po 1950-2024: solo TERMICHE (senza z500).
# Le temperature arrivano da Open-Meteo in ~ore, lo z500 dalla coda CDS in ~giorni:
# questo stadio risponde subito a "il modello regge su 75 anni?" con il modello
# termiche; il modello completo (+z500) arriva da run_75y_eval.sh quando il CDS consegna.
cd "$(dirname "$0")/../.."

VARS=(tmax tmin tmean)
YEARS=($(seq 1950 2024))
TOTAL=$((${#VARS[@]} * ${#YEARS[@]}))

echo "[$(date '+%F %T')] attendo $TOTAL chunk termici in data/enriched_chunks/ ..."
while true; do
    missing=0
    for v in $VARS; do
        for y in $YEARS; do
            f="data/enriched_chunks/${v}_${y}.nc"
            [[ -s $f ]] || ((missing++))
        done
    done
    if ((missing == 0)); then break; fi
    echo "[$(date '+%F %T')] mancano ancora $missing/$TOTAL chunk."
    sleep 300
done

echo "[$(date '+%F %T')] tutti i chunk termici presenti."
if [[ -d data/om_cache ]]; then
    .venv/bin/python -u scripts/download/download_temps_openmeteo.py || exit 1
fi
echo "[$(date '+%F %T')] merge sole termiche..."
.venv/bin/python -u scripts/download/download_era5_enriched.py --start 1950 --end 2024 \
    --vars tmax tmin tmean \
    --out data/era5_daily_temps_1950_2024.nc || exit 1

echo "[$(date '+%F %T')] valutazione sulle sole termiche..."
.venv/bin/python -u src/evaluation/honest_eval.py --data data/era5_daily_temps_1950_2024.nc \
    --train-end 2010 --val-end 2017 --bootstrap 1000 --leads 3 --img-suffix _75y_termiche

echo "[$(date '+%F %T')] FATTO (valutazione 75y sulle sole variabili termiche). Il +z500 arriva da run_75y_eval.sh."
