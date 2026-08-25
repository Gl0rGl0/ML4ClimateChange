"""Download notturno: ERA5-Land daily statistics ad alta risoluzione (0.1°)
su Gargano/Puglia, 2015-2025. Serve per label heatwave e valutazione locale
(la griglia europea a 1° resta per i predittori di larga scala).

Uso (lanciare e lasciare andare, riprende da dove era se interrotto):
    python code/heatwave/download_gargano.py

Richiede ~/.cdsapirc configurato (vedi docs/01_data_download.ipynb).
Una richiesta per (anno, statistica): richieste piccole, coda CDS più rapida,
e in caso di errore si perde solo un file.
"""
import os
import time
import zipfile

import cdsapi

DATASET = "derived-era5-land-daily-statistics"
DATA_DIR = "./data/gargano"
YEARS = range(2015, 2026)
STATISTICS = ["daily_maximum", "daily_minimum", "daily_mean"]
# Bounding box Gargano/Puglia nord con margine (North, West, South, East)
AREA = [43.0, 14.0, 40.0, 17.5]
MAX_RETRIES = 3

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]


def download_one(client: cdsapi.Client, year: int, statistic: str) -> None:
    stat_short = statistic.replace("daily_", "")  # maximum/minimum/mean
    out_nc = os.path.join(DATA_DIR, f"era5land_gargano_t2m_{stat_short}_{year}.nc")
    if os.path.exists(out_nc):
        print(f"[skip] {os.path.basename(out_nc)} esiste già.")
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
            print(f"[download] {year} {statistic} (tentativo {attempt}/{MAX_RETRIES})...")
            client.retrieve(DATASET, params).download(tmp_zip)
            break
        except Exception as e:
            print(f"  [errore] {e}")
            if attempt == MAX_RETRIES:
                print(f"  [FALLITO] {year} {statistic}: salto, rilanciare lo script per riprovare.")
                return
            time.sleep(60 * attempt)

    # Il CDS restituisce uno zip contenente il .nc: estrai e rinomina
    try:
        with zipfile.ZipFile(tmp_zip) as z:
            nc_names = [n for n in z.namelist() if n.endswith(".nc")]
            if len(nc_names) != 1:
                raise RuntimeError(f"attesi 1 .nc nello zip, trovati: {z.namelist()}")
            z.extract(nc_names[0], DATA_DIR)
            os.replace(os.path.join(DATA_DIR, nc_names[0]), out_nc)
    except zipfile.BadZipFile:
        # A volte il CDS restituisce direttamente il NetCDF
        os.replace(tmp_zip, out_nc)
        print(f"[ok] {os.path.basename(out_nc)} (risposta era già NetCDF)")
        return
    finally:
        if os.path.exists(tmp_zip):
            os.remove(tmp_zip)
    print(f"[ok] {os.path.basename(out_nc)}")


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    client = cdsapi.Client()
    todo = [(y, s) for y in YEARS for s in STATISTICS]
    print(f"{len(todo)} richieste totali (anni {YEARS.start}-{YEARS.stop - 1} x {len(STATISTICS)} statistiche).")
    for year, statistic in todo:
        download_one(client, year, statistic)
    print("\nCompletato. Verifica i file in", DATA_DIR)


if __name__ == "__main__":
    main()
