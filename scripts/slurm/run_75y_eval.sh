#!/bin/zsh
# Orchestratore della valutazione robusta Po 1950-2024.
# Aspetta che tutti i chunk (tmax/tmin/tmean/z500 x 1950-2024) siano scaricati,
# poi fonde nel file unico e lancia honest_eval con gli split lunghi + CI bootstrap.
# Pensato per girare in background: tutto l'output va su data/eval_75y.log.
cd "$(dirname "$0")/../.."

VARS=(tmax tmin tmean z500)
YEARS=($(seq 1950 2024))
TOTAL=$((${#VARS[@]} * ${#YEARS[@]}))

echo "[$(date '+%F %T')] attendo $TOTAL chunk in data/enriched_chunks/ ..."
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
    sleep 600
done

echo "[$(date '+%F %T')] tutti i chunk presenti."
# Riallinea le temperature alla fonte Open-Meteo (cache su disco -> istantaneo): se il
# downloader CDS sequenziale ha sovrascritto un anno mentre arrivavano i chunk, qui si
# ripristina una serie OMOGENEA (stessa fonte/quantizzazione su tutti i 75 anni).
if [[ -d data/om_cache ]]; then
    .venv/bin/python -u scripts/download/download_temps_openmeteo.py || exit 1
fi
echo "[$(date '+%F %T')] merge..."
.venv/bin/python -u scripts/download/download_era5_enriched.py --start 1950 --end 2024 \
    --vars tmax tmin tmean z500 || exit 1

echo "[$(date '+%F %T')] merge fatto: valutazione (train 1950-2010 / val 2011-2017 / test 2018-2024)..."
.venv/bin/python -u src/evaluation/honest_eval.py --data data/era5_daily_enriched_1950_2024.nc \
    --train-end 2010 --val-end 2017 --bootstrap 1000 --leads 3 --img-suffix _75y

echo "[$(date '+%F %T')] FATTO. Risultati qui sopra e reliability in results/figures/early_warning/."
