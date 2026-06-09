"""
Downloader di RIPIEGO per l'umidita' del suolo (swvl1) da ARCO-ERA5 su Google Cloud,
quando la collection CDS derived-era5-single-levels e' DOWN.

ARCO-ERA5 e' lo store zarr cloud-optimized di ERA5 (accesso anonimo, niente CDS). Per il
nostro caso ha un costo: il chunking e' (1 ora, globo intero), quindi per il riquadro del
Po su 6 anni si scaricano ~52k chunk (~210 GB di transfer) per tenerne 25 celle. E' lento
ma fattibile (~2h) ed e' l'unica via mentre il CDS single-levels e' giu'.

Uso:  .venv/bin/python download_swvl1_arco.py            # scarica 2018-2023 e monta nel file
      .venv/bin/python download_swvl1_arco.py --test     # valida la logica su 1 settimana
"""
import os
import glob
import argparse
import numpy as np
import pandas as pd
import xarray as xr

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VAR = "volumetric_soil_water_layer_1"
CHUNK_DIR = "./data/enriched_chunks"
ENRICHED = "./data/era5_daily_enriched_2018_2023.nc"
AREA = dict(latitude=slice(46.0, 45.0), longitude=slice(9.0, 10.0))  # Po, lat decrescente
YEARS = list(range(2018, 2024))


def open_arco():
    # chunks per-giorno (24 ore) -> dask parallelizza le letture concorrenti su gcsfs
    return xr.open_zarr(URL, chunks={"time": 24}, storage_options={"token": "anon"})


def daily_mean(ds, t0, t1):
    da = ds[VAR].sel(**AREA, time=slice(t0, t1))
    return da.resample(time="1D").mean().compute()


def merge_into_enriched():
    parts = sorted(glob.glob(f"{CHUNK_DIR}/swvl1_*.nc"))
    parts = [p for p in parts if any(f"swvl1_{y}.nc" in p for y in YEARS)]
    if not parts:
        print("nessun chunk swvl1 da montare."); return
    sw = xr.concat([xr.open_dataset(p)["swvl1"] for p in parts], dim="time").sortby("time")
    enr = xr.open_dataset(ENRICHED)
    tn = "valid_time" if "valid_time" in enr.coords else "time"
    enr_dates = pd.to_datetime(enr[tn].values).normalize()
    # allinea swvl1 alla griglia/tempo del file enriched (per data, e per coord lat/lon esatte)
    sw = sw.assign_coords(time=pd.to_datetime(sw["time"].values).normalize())
    sw = sw.reindex(latitude=enr["latitude"].values, longitude=enr["longitude"].values,
                    method="nearest", tolerance=0.01)
    sw = sw.reindex(time=enr_dates)
    da = xr.DataArray(sw.values, dims=(tn, "latitude", "longitude"),
                      coords={tn: enr[tn], "latitude": enr["latitude"], "longitude": enr["longitude"]})
    n_nan = int(np.isnan(da.values).sum())
    enr = enr.assign(swvl1=da)
    enr.to_netcdf(ENRICHED + ".tmp"); os.replace(ENRICHED + ".tmp", ENRICHED)
    print("swvl1 montato. Variabili:", list(xr.open_dataset(ENRICHED).data_vars),
          "| NaN nella serie:", n_nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="valida su 1 settimana, niente download lungo")
    args = ap.parse_args()
    os.makedirs(CHUNK_DIR, exist_ok=True)

    if args.test:
        print("TEST: 1 settimana (2022-07-10..2022-07-16) da ARCO...", flush=True)
        ds = open_arco()
        d = daily_mean(ds, "2022-07-10", "2022-07-16")
        print("shape:", d.shape, "(atteso 7,5,5)")
        print("lat:", d.latitude.values, "\nlon:", d.longitude.values)
        print("valori (m3/m3):", np.round(d.values[:, 0, 0], 3))
        enr = xr.open_dataset(ENRICHED)
        print("enr lat:", enr["latitude"].values, "| enr lon:", enr["longitude"].values)
        match = (np.allclose(sorted(d.latitude.values), sorted(enr["latitude"].values), atol=0.01)
                 and np.allclose(sorted(d.longitude.values), sorted(enr["longitude"].values), atol=0.01))
        print("GRIGLIA ALLINEATA:", match)
        return

    print(f"Download swvl1 {YEARS[0]}-{YEARS[-1]} da ARCO (~210 GB transfer, ~2h). Riprendibile.", flush=True)
    ds = open_arco()
    for y in YEARS:
        out = f"{CHUNK_DIR}/swvl1_{y}.nc"
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"[swvl1 {y}] gia presente, salto.", flush=True); continue
        print(f"[swvl1 {y}] download+resample da ARCO...", flush=True)
        d = daily_mean(ds, f"{y}-01-01", f"{y}-12-31")
        d.rename("swvl1").to_netcdf(out)
        print(f"[swvl1 {y}] salvato ({d.sizes['time']} giorni).", flush=True)
    merge_into_enriched()
    print("FATTO.", flush=True)


if __name__ == "__main__":
    main()
