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
import json
import time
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


def chunk_ready(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


def download_pool(client, todo, inflight_max, state_path):
    """Tiene fino a `inflight_max` richieste in coda al CDS contemporaneamente.

    Il collo di bottiglia e' l'attesa in coda (~15-30 min a richiesta), non la banda:
    con N richieste in volo il tempo totale scende di ~N volte. I request_id vengono
    salvati in `state_path` cosi' un riavvio si riaggancia alle richieste gia' in coda
    invece di risottometterle. Il download scrive su `.part` e poi rinomina (atomico):
    nessun altro processo puo' scambiare un file a meta' per un chunk completo.
    """
    state = {}
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)

    def save_state():
        with open(state_path, "w") as f:
            json.dump(state, f, indent=1)

    todo_dict = {key: (path, collection, req) for key, path, collection, req in todo}
    inflight = {}  # key -> Remote

    # riaggancio alle richieste sopravvissute a un run precedente
    for key in list(state.keys()):
        if key not in todo_dict:
            state.pop(key)
            continue
        try:
            r = client.get_remote(state[key])
            inflight[key] = r
            print(f"[{key}] riagganciato a richiesta gia' in coda ({state[key]}).", flush=True)
        except Exception:
            state.pop(key)
    save_state()

    pending = [k for k in todo_dict if k not in inflight]
    done = 0
    total = len(todo_dict)
    while pending or inflight:
        while pending and len(inflight) < inflight_max:
            key = pending.pop(0)
            path, collection, req = todo_dict[key]
            r = client.submit(collection, req)
            inflight[key] = r
            state[key] = r.request_id
            save_state()
            print(f"[{key}] in coda al CDS ({len(inflight)} in volo).", flush=True)
        time.sleep(15)
        for key in list(inflight.keys()):
            r = inflight[key]
            path = todo_dict[key][0]
            try:
                if not r.results_ready:
                    continue
                r.download(target=path + ".part")
                os.replace(path + ".part", path)
                try:
                    r.delete()
                except Exception:
                    pass
            except Exception as e:
                msg = str(e).splitlines()[-1] if str(e) else repr(e)
                print(f"[{key}] ERRORE ({msg}): rimetto in coda.", flush=True)
                inflight.pop(key)
                state.pop(key, None)
                save_state()
                pending.append(key)
                continue
            inflight.pop(key)
            state.pop(key, None)
            save_state()
            done += 1
            print(f"[{key}] scaricato ({done}/{total}).", flush=True)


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
    ap.add_argument("--inflight", type=int, default=1,
                    help="quante richieste tenere in coda al CDS in parallelo (default 1 = "
                         "comportamento storico sequenziale). Il tempo e' quasi tutto attesa "
                         "in coda, quindi 6-8 accelera di ~6-8 volte.")
    ap.add_argument("--no-merge", action="store_true",
                    help="solo download dei chunk, senza file finale (utile per run paralleli "
                         "su sottoinsiemi di variabili).")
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

    # 1) Download per (job, anno) — pool di richieste parallele (vedi download_pool)
    todo = []
    for name, collection, cds_var, ivar, stat, extra in jobs:
        for year in years:
            path = f"{args.chunk_dir}/{name}_{year}.nc"
            if chunk_ready(path):
                continue
            todo.append((f"{name} {year}", path, collection,
                         build_request(cds_var, stat, year, args.area, extra)))
    print(f"Chunk gia' presenti: {len(jobs) * len(years) - len(todo)} | da scaricare: {len(todo)}",
          flush=True)
    if todo:
        download_pool(client, todo, args.inflight,
                      os.path.join(args.chunk_dir, "_requests.json"))

    if args.no_merge:
        print("\n--no-merge: salto la fusione finale.", flush=True)
        return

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
