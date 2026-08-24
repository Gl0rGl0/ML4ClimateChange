"""Download Z500 (geopotenziale a 500 hPa) da ERA5 pressure-levels daily statistics,
1950-2024, su box SINOTTICO largo (Mediterraneo centrale / Europa).

Stream B dell'early-warning: Z500 e' la firma del BLOCCO ANTICICLONICO che *causa*
le ondate di calore giorni prima -> predittore causale, non sintomo. Il box e' piu'
largo di quello locale (Capitanata) perche' i blocchi sono strutture a grande scala;
la feature sara' l'anomalia media/gradiente regionale.

NB: Z500 esiste solo nei pressure-levels ERA5 (ERA5-Land e Open-Meteo NON hanno campi in
quota). Risoluzione 0.25°. Una richiesta per anno (daily_mean) -> sotto il limite di costo.

Uso (resumabile, salta i file gia' presenti):
    python download_z500.py            # 1950-2024, newest-first
    python download_z500.py 1990       # solo un anno (test)

Legge le credenziali da ~/.cdsapirc (cdsapi) oppure da env CDSAPI_URL / CDSAPI_KEY
(cosi' si puo' lanciare su un account CDS diverso per parallelizzare).
"""
import os
import sys
import time
import zipfile

import cdsapi

DATASET = "derived-era5-pressure-levels-daily-statistics"
DATA_DIR = "./data/z500"
YEARS = range(1950, 2025)  # 1950-2024
# Box sinottico (North, West, South, East): Europa centro-occidentale + Mediterraneo centrale.
# Cattura la cresta anticiclonica a monte/sopra la Puglia. Regolabile.
AREA = [55.0, -5.0, 32.0, 28.0]

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
MAX_RETRIES = 3


def download_one(client: cdsapi.Client, year: int) -> None:
    out_nc = os.path.join(DATA_DIR, f"era5_z500_{year}.nc")
    if os.path.exists(out_nc):
        print(f"[skip] {os.path.basename(out_nc)} esiste gia'.", flush=True)
        return

    params = {
        "product_type": ["reanalysis"],
        "variable": ["geopotential"],
        "pressure_level": ["500"],
        "year": str(year),
        "month": ALL_MONTHS,
        "day": ALL_DAYS,
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
        "format": "netcdf",
        "download_format": "zip",
    }

    tmp_zip = out_nc + ".zip.part"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"[download] z500 {year} (tentativo {attempt}/{MAX_RETRIES})...", flush=True)
            client.retrieve(DATASET, params).download(tmp_zip)
            break
        except Exception as e:
            print(f"  [errore] {e}", flush=True)
            if attempt == MAX_RETRIES:
                print(f"  [FALLITO] z500 {year}: salto, rilanciare per riprovare.", flush=True)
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
    years = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else sorted(YEARS, reverse=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    client = cdsapi.Client()
    print(f"{len(years)} richieste (z500 daily_mean), box {AREA}.", flush=True)
    done = 0
    for year in years:
        download_one(client, year)
        done += 1
        print(f"  --- avanzamento: {done}/{len(years)} ---", flush=True)
    print("\nCompletato. File in", DATA_DIR, flush=True)


if __name__ == "__main__":
    main()
