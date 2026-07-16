#!/bin/bash
# Stato download Capitanata (temperature ERA5-Land + z500) sul cluster T4.
# Eseguibile da chiunque abbia accesso:
#     bash ~/cesari/ml4climate/dl_status.sh
# oppure da locale in una riga:
#     ssh -i <chiave> mldm@10.20.30.43 'bash ~/cesari/ml4climate/dl_status.sh'
set -u
WD="${WD:-$HOME/cesari/ml4climate}"
TDIR="$WD/data/gargano"; ZDIR="$WD/data/z500"
TTOT=225   # temperature: 75 anni x 3 statistiche
ZTOT=75    # z500: 75 anni x 1 (daily_mean)

count() { ls "$1"/*.nc 2>/dev/null | wc -l | tr -d ' '; }
bar() { local p=$1 f=$(( $1 / 5 )) i o=""; for ((i=0;i<20;i++)); do [ $i -lt $f ] && o="$o#" || o="$o."; done; echo "$o"; }

tn=$(count "$TDIR"); zn=$(count "$ZDIR")
tp=$(( TTOT>0 ? tn*100/TTOT : 0 )); zp=$(( ZTOT>0 ? zn*100/ZTOT : 0 ))
np=$(( $(pgrep -fc download_capitanata.py 2>/dev/null || echo 0) + $(pgrep -fc download_z500.py 2>/dev/null || echo 0) ))

echo "============ Download Capitanata (cluster T4) ============"
echo "processi   : $np/4 attivi (temps-A/B + z500-A/B, 2 account CDS in parallelo)"
echo "temperature: [$(bar $tp)] ${tp}%   ${tn}/${TTOT} file"
echo "z500       : [$(bar $zp)] ${zp}%   ${zn}/${ZTOT} file"
echo "-- coda corrente per stream --"
for pair in "temps-A:download" "temps-B:download_B" "z500-A:z500_A" "z500-B:z500_B"; do
  name=${pair%%:*}; f=${pair##*:}
  last=$(grep -E 'download\]|\[ok\]|\[skip\]|errore|FALLITO' "$WD/logs/$f.log" 2>/dev/null | tail -1)
  printf "  %-8s %s\n" "$name" "${last:-(nessun log)}"
done
wl=$(tail -1 "$WD/logs/watchdog.log" 2>/dev/null); [ -n "$wl" ] && echo "watchdog   : $wl"
echo "========================================================="
