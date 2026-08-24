#!/bin/zsh
# STADIO A della valutazione Po 1950-2024: solo TERMICHE (senza z500).
# Le temperature arrivano da Open-Meteo in ~ore, lo z500 dalla coda CDS in ~giorni:
# questo stadio risponde subito a "il modello regge su 75 anni?" con il modello
# termiche; il modello completo (+z500) arriva da run_75y_eval.sh quando il CDS consegna.
cd "$(dirname "$0")"

VARS=(tmax tmin tmean)
YEARS=($(seq 1950 2024))
TOTAL=$((${#VARS[@]} * ${#YEARS[@]}))

echo "[$(date '+%F %T')] attendo $TOTAL chunk temperature..."
while true; do
    missing=0
    for v in $VARS; do
        for y in $YEARS; do
            [[ -s data/enriched_chunks/${v}_${y}.nc ]] || ((missing++))
        done
    done
    ((missing == 0)) && break
    echo "[$(date '+%F %T')] mancano ancora $missing/$TOTAL chunk temperature."
    sleep 300
done

# riallinea alla fonte Open-Meteo (cache -> istantaneo): serie omogenea anche se il
# downloader CDS sequenziale ha sovrascritto qualche anno nel frattempo
.venv/bin/python -u download_temps_openmeteo.py || exit 1

echo "[$(date '+%F %T')] merge temperature..."
.venv/bin/python -u download_era5_enriched.py --start 1950 --end 2024 \
    --vars tmax tmin tmean --out data/era5_daily_temps_1950_2024.nc || exit 1

echo "[$(date '+%F %T')] valutazione TERMICHE (train 1950-2010 / val 2011-2017 / test 2018-2024)..."
.venv/bin/python -u honest_eval.py --data data/era5_daily_temps_1950_2024.nc \
    --train-end 2010 --val-end 2017 --bootstrap 1000 --leads 3

echo "[$(date '+%F %T')] FATTO (stadio A, termiche). Il +z500 arriva da run_75y_eval.sh."
