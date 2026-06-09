"""
Scaricatore ERA5 GIORNALIERO ARRICCHITO - daily statistics (Copernicus CDS).

Scarica le feature per la previsione delle ondate di calore. Due famiglie:
  - sintomi termici (single-levels): tmax/tmin/tmean, dewpoint;
  - PREDITTORI SINOTTICI/causali, ortogonali alla temperatura:
      * umidita' del suolo (volumetric_soil_water_layer_1) - memoria fisica: suolo secco
        -> il caldo si auto-amplifica; informazione che le finestre di sola T non hanno;
      * Z500 (geopotenziale a 500 hPa, pressure-levels) - firma dei blocchi anticiclonici
        che CAUSANO le ondate giorni prima; predittore causale, non sintomo.
Servono a battere la persistenza anche a corto raggio (vedi REVIEW.md, "La vera frontiera").

Una richiesta per (variabile, anno) -> sempre sotto il limite di costo CDS.
Riprendibile (salta i chunk gia' presenti). Alla fine unisce tutto in un unico file.

Esempi:
  # finestra "demo" usata dal notebook (default) - aggiunge swvl1+z500 al file esistente
  python download_era5_enriched.py

  # finestra "test vero" per una valutazione robusta sul Po (75 anni -> centinaia di eventi),
  # SNELLA: solo le 4 variabili usate dal modello finale (no dewpoint/swvl1, testati-neutri)
  python download_era5_enriched.py --start 1950 --end 2024 --vars tmax tmin tmean z500
  # -> produce data/era5_daily_enriched_1950_2024.nc (~7 MB su disco)
  #    (poi nel notebook punta `enriched_file` a questo file)

Nota: e' LUNGO (6 variabili x N anni richieste in coda al CDS) ma riprendibile:
se si interrompe, rilancialo e riparte dai chunk mancanti.
"""
import os
import glob
import argparse
import xarray as xr
from ecmwf.datastores import Client

SL = "derived-era5-single-levels-daily-statistics"
PL = "derived-era5-pressure-levels-daily-statistics"

# (nome amichevole, collection, variabile CDS, var interna, statistica, extra-params)
JOBS = [
    ("tmax",     SL, "2m_temperature",                "t2m",   "daily_maximum", {}),
    ("tmin",     SL, "2m_temperature",                "t2m",   "daily_minimum", {}),
    ("tmean",    SL, "2m_temperature",                "t2m",   "daily_mean",    {}),
    ("dewpoint", SL, "2m_dewpoint_temperature",       "d2m",   "daily_mean",    {}),
    # z500 PRIMA di swvl1: confermata valida, cosi' la munizione causale arriva subito
    # anche se la richiesta del suolo dovesse di nuovo incappare nei 500 del CDS.
    ("z500",     PL, "geopotential",                  "z",     "daily_mean",    {"pressure_level": ["500"]}),
    ("swvl1",    SL, "volumetric_soil_water_layer_1", "swvl1", "daily_mean",    {}),
]


def build_request(cds_var, stat, year, area, extra):
    req = {
        "product_type": ["reanalysis"],
        "variable": [cds_var],
        "year": [year],
        "month": [f"{i:02d}" for i in range(1, 13)],
        "day": [f"{i:02d}" for i in range(1, 32)],
        "daily_statistic": stat,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": area,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    req.update(extra)
    return req


def tname(ds):
    return "valid_time" if "valid_time" in ds.coords else "time"


def main():
    ap = argparse.ArgumentParser(description="Download ERA5 daily enriched (heatwave features).")
    ap.add_argument("--start", type=int, default=2018, help="anno iniziale (default 2018)")
    ap.add_argument("--end", type=int, default=2023, help="anno finale incluso (default 2023)")
    ap.add_argument("--area", type=float, nargs=4, metavar=("N", "W", "S", "E"),
                    default=[46.0, 9.0, 45.0, 10.0], help="bounding box N W S E (default: Po)")
    ap.add_argument("--out", default=None, help="file di output (default: auto in ./data/)")
    ap.add_argument("--chunk-dir", default="./data/enriched_chunks", help="cartella dei chunk")
    ap.add_argument("--vars", nargs="+", default=None, metavar="NOME",
                    help="sottoinsieme di variabili (default: tutte). Per il modello finale su "
                         "tante annate bastano le 4 usate: --vars tmax tmin tmean z500 "
                         "(dewpoint e swvl1 sono testati-neutri, esclusi dal modello).")
    args = ap.parse_args()

    jobs = [j for j in JOBS if not args.vars or j[0] in args.vars]
    if not jobs:
        raise SystemExit("Nessuna variabile valida in --vars. Disponibili: %s"
                         % ", ".join(j[0] for j in JOBS))
    years = [str(y) for y in range(args.start, args.end + 1)]
    out_file = args.out or f"./data/era5_daily_enriched_{args.start}_{args.end}.nc"
    os.makedirs(args.chunk_dir, exist_ok=True)
    client = Client()
    print(f"Periodo {args.start}-{args.end} ({len(years)} anni) | area {args.area} -> {out_file}")
    print(f"Variabili: {[j[0] for j in jobs]} | richieste: {len(jobs) * len(years)} (riprendibile).",
          flush=True)

    # 1) Download per (job, anno)
    for name, collection, cds_var, ivar, stat, extra in jobs:
        for year in years:
            path = f"{args.chunk_dir}/{name}_{year}.nc"
            if os.path.exists(path) and os.path.getsize(path) > 0:
                print(f"[{name} {year}] gia presente, salto.", flush=True)
                continue
            print(f"[{name} {year}] richiesta in coda al CDS...", flush=True)
            client.retrieve(collection, build_request(cds_var, stat, year, args.area, extra), target=path)
            print(f"[{name} {year}] scaricato.", flush=True)

    # 2) Concatena per variabile e unisci in un unico Dataset
    merged = None
    for name, collection, cds_var, ivar, stat, extra in jobs:
        parts = sorted(glob.glob(f"{args.chunk_dir}/{name}_*.nc"))
        # tieni solo gli anni richiesti in questa run
        parts = [p for p in parts if any(f"{name}_{y}.nc" in p for y in years)]
        if not parts:
            print(f"[{name}] nessun chunk, salto.", flush=True)
            continue
        dss = [xr.open_dataset(p) for p in parts]
        tn = tname(dss[0])
        da = xr.concat(dss, dim=tn).sortby(tn)[ivar].rename(name)
        # Z500 arriva con la dim pressure_level (size 1): la collassiamo
        if "pressure_level" in da.dims:
            da = da.isel(pressure_level=0, drop=True)
        merged = da.to_dataset() if merged is None else merged.assign({name: da})
        for d in dss:
            d.close()

    merged.to_netcdf(out_file)
    print(f"\nFile finale: {out_file}", flush=True)
    print("Variabili:", list(merged.data_vars), "| dims:", dict(merged.sizes), flush=True)


if __name__ == "__main__":
    main()
