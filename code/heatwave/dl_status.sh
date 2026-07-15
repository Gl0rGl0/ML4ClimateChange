#!/bin/bash
# Stato del download ERA5-Land Capitanata (1950-2024).
# Eseguibile da chiunque abbia accesso al cluster:
#     bash ~/cesari/ml4climate/dl_status.sh
# oppure da locale in una riga:
#     ssh -i <chiave> mldm@10.20.30.43 'bash ~/cesari/ml4climate/dl_status.sh'
set -u

DIR="${DL_DIR:-$HOME/cesari/ml4climate/data/gargano}"
LOG="${DL_LOG:-$HOME/cesari/ml4climate/logs/download.log}"
Y0=1950; Y1=2024
STATS=(maximum minimum mean)

nyears=$(( Y1 - Y0 + 1 ))
total=$(( nyears * ${#STATS[@]} ))
have=$(ls "$DIR"/era5land_capitanata_t2m_*.nc 2>/dev/null | wc -l | tr -d ' ')
[ "$total" -gt 0 ] && pct=$(( have * 100 / total )) || pct=0

echo "================ Download ERA5-Land Capitanata (1950-2024) ================"
if pgrep -af "download_capitanata" >/dev/null 2>&1; then
  echo "processo   : IN CORSO"
else
  echo "processo   : fermo (rilancia per riprendere: vedi CLUSTER.md)"
fi

# barra [####........] NN%
filled=$(( pct / 5 )); bar=""
for ((i=0;i<20;i++)); do [ "$i" -lt "$filled" ] && bar="$bar#" || bar="$bar."; done
echo "avanzamento: [$bar] ${pct}%   (${have}/${total} file)"

# per statistica
for s in "${STATS[@]}"; do
  n=$(ls "$DIR"/era5land_capitanata_t2m_${s}_*.nc 2>/dev/null | wc -l | tr -d ' ')
  printf "  %-8s : %2d / %d anni\n" "$s" "$n" "$nyears"
done

# anni ancora mancanti (compatto, primi 15)
missing=()
for ((y=Y0; y<=Y1; y++)); do
  for s in "${STATS[@]}"; do
    [ -f "$DIR/era5land_capitanata_t2m_${s}_${y}.nc" ] || missing+=("${y}/${s:0:3}")
  done
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "mancanti   : ${#missing[@]}  (es: ${missing[*]:0:15}$([ ${#missing[@]} -gt 15 ] && echo ' ...'))"
else
  echo "mancanti   : 0  -> COMPLETO"
fi

echo "-- ultime righe log --"
tail -n 3 "$LOG" 2>/dev/null || echo "  (nessun log $LOG)"
echo "=========================================================================="
