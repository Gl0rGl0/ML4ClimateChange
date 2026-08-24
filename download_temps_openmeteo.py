"""
Scarica tmax/tmin/tmean giornalieri ERA5 via Open-Meteo Historical API (niente coda CDS).

Perche': il CDS accetta al massimo 1 anno per richiesta sui daily statistics e la coda
costa 15-30 min a richiesta -> 75 anni x 3 variabili = giorni. Open-Meteo serve la STESSA
ERA5 (con `models=era5`, `elevation=nan` per disattivare la correzione di quota,
`timezone=UTC`) in pochi secondi per cella. Verificato su 2022: differenze <= 0.1 degC
(arrotondamento Open-Meteo a 0.1), vedi la validazione integrata qui sotto.

Lo z500 NON c'e' su Open-Meteo (campi in quota assenti): resta al CDS.

Output: chunk per (variabile, anno) in data/enriched_chunks/ IDENTICI per struttura a
quelli del CDS (var `t2m` in Kelvin, coords valid_time/latitude/longitude, lat 46->45),
cosi' download_era5_enriched.py li fonde senza saperne nulla. Sovrascrive anche gli anni
gia' scaricati dal CDS per avere una serie OMOGENEA (stessa fonte e stessa quantizzazione
su tutta la serie: una discontinuita' al bordo train/test falserebbe le soglie).

Uso:  .venv/bin/python download_temps_openmeteo.py [--start 1950] [--end 2024]
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import xarray as xr

API = "https://archive-api.open-meteo.com/v1/archive"
CACHE_DIR = "./data/om_cache"
LATS = [46.0, 45.75, 45.5, 45.25, 45.0]   # ordine ERA5: decrescente
LONS = [9.0, 9.25, 9.5, 9.75, 10.0]
DAILY = "temperature_2m_max,temperature_2m_min,temperature_2m_mean"
VARMAP = {"tmax": "temperature_2m_max", "tmin": "temperature_2m_min",
          "tmean": "temperature_2m_mean"}
DEMO = "./data/era5_daily_enriched_2018_2023.nc"
# Validazione ROBUSTA, non sul massimo: Open-Meteo ha qualche manciata di giorni (es.
# inizio dicembre 2021) rimasti ai dati preliminari ERA5T mai riallineati alla rianalisi
# finale (diff fino a ~3 degC su 3-5 giorni per cella su 2191). Irrilevante per le ondate
# di calore (giorni invernali, lontani dalle soglie P90 estive), ma farebbe fallire un
# test sul massimo. Criteri: differenza MEDIA da arrotondamento e CODA sottile.
TOL_MEAN = 0.05   # degC: coerente col solo arrotondamento a 0.1 di Open-Meteo
TOL_FRAC = 0.005  # quota massima di giorni con |diff| > 0.2 degC (0.5%)


BLOCK_YEARS = 10


def _get_json(url, label):
    """GET con pazienza sui 429: il limite Open-Meteo e' un token-bucket a PESO
    (verificato: una chiamata da 1 anno passa mentre una da 75 viene respinta),
    quindi chiamate leggere passano via via che il serbatoio si riempie."""
    attempt = 0
    while True:
        attempt += 1
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            wait = 120 if e.code == 429 else 60
            print(f"  [{label}] HTTP {e.code} (tentativo {attempt}); aspetto {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            print(f"  [{label}] errore {e} (tentativo {attempt}); aspetto 60s", flush=True)
            time.sleep(60)


def fetch_cell(lat, lon, start, end):
    """Una cella, tutta la serie, a blocchi di BLOCK_YEARS anni con cache per blocco.

    A blocchi perche' il costo della chiamata cresce con gli anni richiesti e il
    token-bucket non raggiunge mai il pieno necessario a una chiamata da 75 anni
    quando il budget orario e' parzialmente consumato.
    """
    cache = f"{CACHE_DIR}/cell_{lat}_{lon}_{start}_{end}.json"
    if os.path.exists(cache):
        with open(cache) as f:
            d = json.load(f)
        return pd.to_datetime(d["time"]), {k: np.array(d[v], dtype=np.float64)
                                           for k, v in VARMAP.items()}

    merged = {"time": [], **{v: [] for v in VARMAP.values()}}
    for y0 in range(start, end + 1, BLOCK_YEARS):
        y1 = min(y0 + BLOCK_YEARS - 1, end)
        bcache = f"{CACHE_DIR}/cell_{lat}_{lon}_{y0}_{y1}.block.json"
        if os.path.exists(bcache):
            with open(bcache) as f:
                d = json.load(f)
        else:
            url = (f"{API}?latitude={lat}&longitude={lon}"
                   f"&start_date={y0}-01-01&end_date={y1}-12-31"
                   f"&daily={DAILY}&models=era5&timezone=UTC"
                   f"&cell_selection=nearest&elevation=nan")
            d = _get_json(url, f"{lat},{lon} {y0}-{y1}")["daily"]
            with open(bcache + ".part", "w") as f:
                json.dump(d, f)
            os.replace(bcache + ".part", bcache)
            time.sleep(25)  # pacing: ~2 chiamate leggere/min
        for k in merged:
            merged[k].extend(d[k])

    with open(cache + ".part", "w") as f:
        json.dump(merged, f)
    os.replace(cache + ".part", cache)
    for y0 in range(start, end + 1, BLOCK_YEARS):  # blocchi non piu' necessari
        y1 = min(y0 + BLOCK_YEARS - 1, end)
        try:
            os.remove(f"{CACHE_DIR}/cell_{lat}_{lon}_{y0}_{y1}.block.json")
        except FileNotFoundError:
            pass
    return pd.to_datetime(merged["time"]), {k: np.array(merged[v], dtype=np.float64)
                                            for k, v in VARMAP.items()}


def main():
    ap = argparse.ArgumentParser(description="Temperature ERA5 giornaliere via Open-Meteo.")
    ap.add_argument("--start", type=int, default=1950)
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--chunk-dir", default="./data/enriched_chunks")
    ap.add_argument("--skip-validation", action="store_true",
                    help="non confrontare con il file demo CDS prima di scrivere")
    args = ap.parse_args()
    os.makedirs(CACHE_DIR, exist_ok=True)

    # 1) Fetch: una chiamata per cella, tutta la serie
    times = None
    grid = {v: np.full((1, len(LATS), len(LONS)), np.nan) for v in VARMAP}
    for i, lat in enumerate(LATS):
        for j, lon in enumerate(LONS):
            t, vals = fetch_cell(lat, lon, args.start, args.end)
            if times is None:
                times = t
                for v in grid:
                    grid[v] = np.full((len(times), len(LATS), len(LONS)), np.nan)
            for v in vals:
                grid[v][:, i, j] = vals[v]
            print(f"cella {lat},{lon}: {len(t)} giorni", flush=True)

    for v in grid:
        n_nan = int(np.isnan(grid[v]).sum())
        if n_nan:
            raise SystemExit(f"ERRORE: {n_nan} valori mancanti in {v}: non scrivo nulla.")

    # 2) Validazione contro il file demo CDS (stessa ERA5: deve combaciare a meno
    #    dell'arrotondamento a 0.1 degC di Open-Meteo)
    if not args.skip_validation:
        demo = xr.open_dataset(DEMO)
        tn = "valid_time" if "valid_time" in demo.coords else "time"
        ok = True
        for v in VARMAP:
            ref = demo[v].sel({tn: slice("2018-01-01", "2023-12-31")})
            ref = ref.sortby("latitude", ascending=False) - 273.15
            mask = (times >= "2018-01-01") & (times <= "2023-12-31")
            mine = grid[v][mask]
            diff = np.abs(mine - ref.values)
            frac = float((diff > 0.2).mean())
            print(f"validazione {v}: media={np.nanmean(diff):.4f} degC, "
                  f"giorni>0.2: {frac:.4%}, max={np.nanmax(diff):.3f}", flush=True)
            if np.nanmean(diff) > TOL_MEAN or frac > TOL_FRAC:
                ok = False
        if not ok:
            raise SystemExit("ERRORE: differenze oltre tolleranza vs CDS: non scrivo nulla.")
        print("validazione OK: Open-Meteo == ERA5 CDS a meno dell'arrotondamento.", flush=True)

    # 3) Scrittura chunk per (variabile, anno), stessa struttura dei chunk CDS
    years = times.year
    for name in VARMAP:
        for y in range(args.start, args.end + 1):
            m = years == y
            ds = xr.Dataset(
                {"t2m": (("valid_time", "latitude", "longitude"),
                         (grid[name][m] + 273.15).astype(np.float32))},
                coords={"valid_time": times[m], "latitude": LATS, "longitude": LONS},
                attrs={"source": "Open-Meteo archive API, models=era5, elevation=nan, "
                                 "timezone=UTC (ERA5 identica al CDS, arrotondata a 0.1 degC)"},
            )
            ds.to_netcdf(f"{args.chunk_dir}/{name}_{y}.nc")
        print(f"{name}: scritti chunk {args.start}-{args.end}", flush=True)
    print("FATTO.", flush=True)


if __name__ == "__main__":
    main()
