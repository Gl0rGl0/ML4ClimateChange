"""merge_capitanata.py - Unisce i file scaricati dal CDS in UN solo NetCDF per l'analisi.

Input (prodotti da download_capitanata.py e download_z500.py, un file per anno):
  data/gargano/era5land_capitanata_t2m_{maximum,minimum,mean}_YYYY.nc  -> var `t2m` (K)
  data/z500/era5_z500_YYYY.nc                                          -> var `z` (m2/s2)

Output: un NetCDF con lo schema che honest_eval.py gia' legge
  tmax, tmin, tmean  (valid_time, latitude, longitude)  in KELVIN, griglia ERA5-Land 0.1deg
  z500               (valid_time)                       indice REGIONALE

Perche' z500 e' un indice 1-D e non una griglia: il geopotenziale a 500 hPa e' stato scaricato
su un box sinottico molto piu' ampio (55N/-5E/32N/28E a 0.25deg) perche' il blocco anticiclonico
che causa le ondate di calore e' un fenomeno di scala sinottica, non di cella. Lo riduciamo alla
media (pesata per cos(lat)) su un sotto-box del Mediterraneo centrale: una serie giornaliera che
honest_eval ripete su tutte le celle. Evita di duplicare 500 volte la stessa informazione.

Uso:  python code/heatwave/merge_capitanata.py \
          --temp-dir data/gargano --z500-dir data/z500 \
          --out data/era5land_capitanata_1950_2024.nc
"""
import os
import glob
import argparse
import numpy as np
import xarray as xr

STATS = {"maximum": "tmax", "minimum": "tmin", "mean": "tmean"}
# Sotto-box per l'indice z500: Mediterraneo centrale, contiene la cresta che si distende
# sull'Italia meridionale nelle ondate di calore (N, E, S, W).
Z500_BOX = (46.0, 22.0, 36.0, 10.0)


def _clean(ds):
    """Toglie il residuo `expver` (ERA5T) e la dimensione singoletto `pressure_level`."""
    if "expver" in ds.dims:
        ds = ds.reduce(np.nanmax, dim="expver", keep_attrs=True)
    elif "expver" in ds.coords:
        ds = ds.drop_vars("expver")
    if "pressure_level" in ds.dims:
        ds = ds.isel(pressure_level=0, drop=True)
    return ds


def merge_temps(temp_dir, years):
    """Concatena i file per-anno delle 3 statistiche in un Dataset tmax/tmin/tmean (K)."""
    out = {}
    for stat, name in STATS.items():
        files = sorted(glob.glob(os.path.join(temp_dir, f"*t2m_{stat}_*.nc")))
        got = {int(f[-7:-3]) for f in files}
        missing = sorted(set(years) - got)
        if missing:
            raise SystemExit(f"[errore] {name}: mancano {len(missing)} anni: {missing[:10]}...")
        das = []
        for f in files:
            if int(f[-7:-3]) not in years:
                continue
            das.append(_clean(xr.open_dataset(f))["t2m"])
        da = xr.concat(das, dim="valid_time").sortby("valid_time")
        out[name] = da
        print(f"  {name}: {len(das)} file -> {da.sizes['valid_time']} giorni, "
              f"griglia {da.sizes['latitude']}x{da.sizes['longitude']}")
    return xr.Dataset(out)


def z500_index(z500_dir, years, box):
    """Media areale (pesata cos(lat)) del geopotenziale 500 hPa -> serie giornaliera 1-D.

    Riduciamo file per file: caricare tutti i 75 anni della griglia sinottica costerebbe
    qualche GB, del tutto inutili visto che ne teniamo una media.
    """
    north, east, south, west = box
    files = sorted(glob.glob(os.path.join(z500_dir, "*_[0-9][0-9][0-9][0-9].nc")))
    got = {int(f[-7:-3]) for f in files}
    missing = sorted(set(years) - got)
    if missing:
        raise SystemExit(f"[errore] z500: mancano {len(missing)} anni: {missing[:10]}...")
    series = []
    for f in files:
        if int(f[-7:-3]) not in years:
            continue
        da = _clean(xr.open_dataset(f))["z"]
        lat_i = np.flatnonzero(((da.latitude >= south) & (da.latitude <= north)).values)
        lon_i = np.flatnonzero(((da.longitude >= west) & (da.longitude <= east)).values)
        sub = da.isel(latitude=lat_i, longitude=lon_i)
        w = np.cos(np.deg2rad(sub.latitude))
        series.append(sub.weighted(w).mean(dim=("latitude", "longitude")))
    z = xr.concat(series, dim="valid_time").sortby("valid_time").rename("z500")
    print(f"  z500: {len(series)} file -> {z.sizes['valid_time']} giorni, "
          f"box {south}-{north}N {west}-{east}E")
    return z


def main():
    ap = argparse.ArgumentParser(description="Merge dei file CDS Capitanata in un solo NetCDF.")
    ap.add_argument("--temp-dir", default="data/gargano")
    ap.add_argument("--z500-dir", default="data/z500")
    ap.add_argument("--start", type=int, default=1950)
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--z500-box", type=float, nargs=4, default=list(Z500_BOX),
                    metavar=("N", "E", "S", "W"), help="sotto-box per l'indice z500")
    ap.add_argument("--out", default="data/era5land_capitanata_1950_2024.nc")
    args = ap.parse_args()
    years = set(range(args.start, args.end + 1))

    print(f"Temperature da {args.temp_dir}/ ({args.start}-{args.end}):")
    ds = merge_temps(args.temp_dir, years)
    print(f"z500 da {args.z500_dir}/:")
    z = z500_index(args.z500_dir, years, args.z500_box)

    # Le due serie devono coprire esattamente gli stessi giorni
    t_t, t_z = ds["valid_time"].values, z["valid_time"].values
    if len(t_t) != len(t_z) or not (t_t == t_z).all():
        raise SystemExit(f"[errore] assi temporali diversi: temperature {len(t_t)} giorni, "
                         f"z500 {len(t_z)} giorni")
    ds["z500"] = z

    # --- controlli di sanita' -----------------------------------------------------------
    n_days = ds.sizes["valid_time"]
    atteso = int((np.datetime64(f"{args.end + 1}-01-01") - np.datetime64(f"{args.start}-01-01"))
                 / np.timedelta64(1, "D"))
    assert n_days == atteso, f"giorni {n_days} != attesi {atteso} (buchi o duplicati)"
    assert len(np.unique(t_t)) == n_days, "date duplicate"
    tmax = ds["tmax"].values
    land = ~np.isnan(tmax).any(axis=0)
    n_land, n_tot = int(land.sum()), land.size
    finite = tmax[np.isfinite(tmax)]
    assert 220 < finite.min() and finite.max() < 340, \
        f"temperature fuori range: {finite.min():.1f}-{finite.max():.1f} K"
    zv = ds["z500"].values
    assert 45000 < zv.min() and zv.max() < 62000, \
        f"z500 fuori range: {zv.min():.0f}-{zv.max():.0f} m2/s2"
    print(f"\nControlli OK: {n_days} giorni ({str(t_t[0])[:10]} -> {str(t_t[-1])[:10]}), "
          f"celle {n_land}/{n_tot} di terra ({100 * (1 - n_land / n_tot):.0f}% mare, atteso: "
          f"ERA5-Land e' land-only)")
    print(f"  tmax {finite.min() - 273.15:.1f} / {finite.max() - 273.15:.1f} degC, "
          f"z500 {zv.min():.0f} / {zv.max():.0f} m2/s2")

    ds.attrs["title"] = "ERA5-Land Capitanata (AI4WATER) + indice z500 regionale"
    ds.attrs["z500_box"] = "N%.1f E%.1f S%.1f W%.1f, media pesata cos(lat)" % tuple(args.z500_box)
    enc = {v: {"dtype": "float32", "zlib": True, "complevel": 4} for v in ds.data_vars}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ds.to_netcdf(args.out, encoding=enc)
    print(f"-> {args.out}  ({os.path.getsize(args.out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
