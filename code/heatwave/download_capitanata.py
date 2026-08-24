"""Download ERA5-Land daily statistics (0.1 gradi) sul Capitanata / Gargano (Puglia),
1950-2024. Sito di studio AI4WATER (Capitanata Coastal Irrigation District).

Stream A dell'early-warning ondate di calore: tmax/tmin/tmean ad alta risoluzione
per label heatwave e feature termiche. Lo Z500 sinottico e' uno stream separato.

Uso (resumabile: rilancia e riprende dai file mancanti):
    python download_capitanata.py            # tutti gli anni 1950-2024
    python download_capitanata.py 2024        # solo il 2024 (test end-to-end)
    python download_capitanata.py 2020 2021   # solo gli anni elencati

Richiede ~/.cdsapirc configurato. Una richiesta per (anno, statistica): piccole,
resumabili, in caso di errore si perde solo un file.
"""
import os
import sys
import time
import zipfile

import cdsapi

DATASET = "derived-era5-land-daily-statistics"
DATA_DIR = "./data/gargano"
YEARS = range(1950, 2025)  # 1950-2024 (75 anni) — stesso standard del run Po
STATISTICS = ["daily_maximum", "daily_minimum", "daily_mean"]
# Bounding box Capitanata/Gargano (North, West, South, East): copre la piana di
# Foggia (CID) + il promontorio del Gargano con margine. Si sottocampiona per i label.
AREA = [43.0, 14.0, 40.0, 17.5]
MAX_RETRIES = 3

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]


def download_one(client: cdsapi.Client, year: int, statistic: str) -> None:
    stat_short = statistic.replace("daily_", "")  # maximum/minimum/mean
    out_nc = os.path.join(DATA_DIR, f"era5land_capitanata_t2m_{stat_short}_{year}.nc")
    if os.path.exists(out_nc):
        print(f"[skip] {os.path.basename(out_nc)} esiste gia'.", flush=True)
        return

    params = {
        "variable": ["2m_temperature"],
        "year": str(year),
        "month": ALL_MONTHS,
        "day": ALL_DAYS,
        "daily_statistic": statistic,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
        "format": "netcdf",
        "download_format": "zip",
    }

    tmp_zip = out_nc + ".zip.part"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"[download] {year} {statistic} (tentativo {attempt}/{MAX_RETRIES})...", flush=True)
            client.retrieve(DATASET, params).download(tmp_zip)
            break
        except Exception as e:
            print(f"  [errore] {e}", flush=True)
            if attempt == MAX_RETRIES:
                print(f"  [FALLITO] {year} {statistic}: salto, rilanciare per riprovare.", flush=True)
                return
            time.sleep(60 * attempt)

    try:
        with zipfile.ZipFile(tmp_zip) as z:
            nc_names = [n for n in z.namelist() if n.endswith(".nc")]
            if len(nc_names) != 1:
                raise RuntimeError(f"attesi 1 .nc nello zip, trovati: {z.namelist()}")
            z.extract(nc_names[0], DATA_DIR)
            os.replace(os.path.join(DATA_DIR, nc_names[0]), out_nc)
    except zipfile.BadZipFile:
        os.replace(tmp_zip, out_nc)
        print(f"[ok] {os.path.basename(out_nc)} (risposta era gia' NetCDF)", flush=True)
        return
    finally:
        if os.path.exists(tmp_zip):
            os.remove(tmp_zip)
    print(f"[ok] {os.path.basename(out_nc)}", flush=True)


def main() -> None:
    # Default: anni dal piu' recente al piu' vecchio. ERA5-Land 0.1° copre certamente
    # 1981->oggi; l'estensione 1950-1980 potrebbe mancare in questo dataset derivato ->
    # scaricando newest-first i dati certi arrivano subito e gli eventuali anni non
    # disponibili falliscono in coda senza bloccare il resto.
    years = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else sorted(YEARS, reverse=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    client = cdsapi.Client()
    todo = [(y, s) for y in years for s in STATISTICS]
    print(f"{len(todo)} richieste ({len(years)} anni x {len(STATISTICS)} statistiche), box {AREA}.", flush=True)
    done = 0
    for year, statistic in todo:
        download_one(client, year, statistic)
        done += 1
        print(f"  --- avanzamento: {done}/{len(todo)} ---", flush=True)
    print("\nCompletato. File in", DATA_DIR, flush=True)


if __name__ == "__main__":
    main()
