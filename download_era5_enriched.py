"""
Scaricatore ERA5 GIORNALIERO ARRICCHITO (Fase B) - daily statistics.

Scarica piu' variabili e piu' anni per la detection arricchita delle ondate di
calore: temperatura max/min/media, dewpoint, vento (u,v) e pressione.

Strategia: una richiesta per (variabile, anno) -> 1 variabile x 1 anno e' sempre
ben sotto il limite di costo del CDS. Riprendibile (salta i chunk gia presenti).
Alla fine unisce tutto in un unico file con nomi di variabile "amichevoli".
"""
import os
import glob
import xarray as xr
from ecmwf.datastores import Client

COLLECTION = "derived-era5-single-levels-daily-statistics"
AREA = [46.0, 9.0, 45.0, 10.0]  # N, W, S, E
YEARS = [str(y) for y in range(2018, 2024)]  # 2018-2023

# (nome amichevole, variabile CDS, var interna, statistica)
# Feature essenziali per le ondate di calore (vento e pressione esclusi).
JOBS = [
    ("tmax",     "2m_temperature",          "t2m", "daily_maximum"),
    ("tmin",     "2m_temperature",          "t2m", "daily_minimum"),
    ("tmean",    "2m_temperature",          "t2m", "daily_mean"),
    ("dewpoint", "2m_dewpoint_temperature", "d2m", "daily_mean"),
]

CHUNK_DIR = "./data/enriched_chunks"
OUT_FILE = "./data/era5_daily_enriched_2018_2023.nc"


def build_request(cds_var, stat, year):
    return {
        "product_type": ["reanalysis"],
        "variable": [cds_var],
        "year": [year],
        "month": [f"{i:02d}" for i in range(1, 13)],
        "day": [f"{i:02d}" for i in range(1, 32)],
        "daily_statistic": stat,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def tname(ds):
    return "valid_time" if "valid_time" in ds.coords else "time"


def main():
    os.makedirs(CHUNK_DIR, exist_ok=True)
    client = Client()

    # 1) Download per (job, anno)
    for name, cds_var, ivar, stat in JOBS:
        for year in YEARS:
            path = f"{CHUNK_DIR}/{name}_{year}.nc"
            if os.path.exists(path) and os.path.getsize(path) > 0:
                print(f"[{name} {year}] gia presente, salto.", flush=True)
                continue
            print(f"[{name} {year}] richiesta in coda al CDS...", flush=True)
            client.retrieve(COLLECTION, build_request(cds_var, stat, year), target=path)
            print(f"[{name} {year}] scaricato.", flush=True)

    # 2) Concatena per variabile e unisci in un unico Dataset
    merged = None
    for name, cds_var, ivar, stat in JOBS:
        parts = sorted(glob.glob(f"{CHUNK_DIR}/{name}_*.nc"))
        if not parts:
            print(f"[{name}] nessun chunk, salto.", flush=True)
            continue
        dss = [xr.open_dataset(p) for p in parts]
        tn = tname(dss[0])
        da = xr.concat(dss, dim=tn).sortby(tn)[ivar]
        da = da.rename(name)
        merged = da.to_dataset() if merged is None else merged.assign({name: da})
        for d in dss:
            d.close()

    merged.to_netcdf(OUT_FILE)
    print(f"\nFile finale: {OUT_FILE}", flush=True)
    print("Variabili:", list(merged.data_vars), "| dims:", dict(merged.sizes), flush=True)


if __name__ == "__main__":
    main()
