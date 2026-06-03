"""
Scaricatore ERA5 GIORNALIERO (daily statistics) per la demo di early-warning.

Usa il dataset gia aggregato al giorno `derived-era5-single-levels-daily-statistics`
(stesso approccio "daily_statistic" dell'esempio del professore in
docs/01_data_download.ipynb). NB: il CDS calcola il costo sui campi ORARI
sottostanti, quindi anche qui conviene scaricare un ANNO alla volta e concatenare.

Scarica tmax e tmean della 2m_temperature per 2021-2022 sull'area Alpi/pianura
padana. Riprendibile: salta i file gia presenti.
"""
import os
import glob
import xarray as xr
from ecmwf.datastores import Client

COLLECTION = "derived-era5-single-levels-daily-statistics"
AREA = [46.0, 9.0, 45.0, 10.0]  # N, W, S, E
YEARS = ["2021", "2022"]

# stat -> file finale concatenato
OUTPUTS = {
    "daily_maximum": "./data/era5_daily_tmax_2021_2022.nc",
    "daily_mean": "./data/era5_daily_tmean_2021_2022.nc",
}
CHUNK_DIR = "./data/daily_chunks"


def build_request(stat, year):
    return {
        "product_type": ["reanalysis"],
        "variable": ["2m_temperature"],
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


def main():
    os.makedirs("./data", exist_ok=True)
    os.makedirs(CHUNK_DIR, exist_ok=True)
    client = Client()

    for stat, out_path in OUTPUTS.items():
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"[{stat}] file finale gia presente, salto.", flush=True)
            continue
        # scarica un anno alla volta
        for year in YEARS:
            path = f"{CHUNK_DIR}/{stat}_{year}.nc"
            if os.path.exists(path) and os.path.getsize(path) > 0:
                print(f"[{stat} {year}] gia presente, salto.", flush=True)
                continue
            print(f"[{stat} {year}] richiesta in coda al CDS...", flush=True)
            client.retrieve(COLLECTION, build_request(stat, year), target=path)
            print(f"[{stat} {year}] scaricato.", flush=True)
        # concatena gli anni lungo il tempo (senza dask)
        parts = sorted(glob.glob(f"{CHUNK_DIR}/{stat}_*.nc"))
        dss = [xr.open_dataset(p) for p in parts]
        tname = "valid_time" if "valid_time" in dss[0].coords else "time"
        ds = xr.concat(dss, dim=tname).sortby(tname)
        ds.to_netcdf(out_path)
        ds.close()
        for d in dss:
            d.close()
        print(f"[{stat}] concatenato -> {out_path}", flush=True)

    # riepilogo
    for stat, out_path in OUTPUTS.items():
        d = xr.open_dataset(out_path)
        print(f"[{stat}] vars={list(d.data_vars)} dims={dict(d.sizes)}", flush=True)
        d.close()
    print("Download giornaliero completato.", flush=True)


if __name__ == "__main__":
    main()
