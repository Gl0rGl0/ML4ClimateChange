"""Definizione dei label "ondata di calore" (heatwave) su griglia ERA5.

Definizione (Perkins & Alexander 2013, semplificata):
  giorno di heatwave = Tmax > 90mo percentile della climatologia di quel
  giorno dell'anno (finestra +/-15 giorni), per almeno 3 giorni consecutivi.

Anti-leakage: la climatologia (i percentili) va calcolata SOLO sugli anni di
train e poi applicata a tutto il periodo.
"""
import numpy as np
import xarray as xr

# Bounding box Gargano/Puglia settentrionale (lat_min, lat_max, lon_min, lon_max)
GARGANO_BOX = (41.0, 42.5, 15.0, 16.5)


def doy_percentile_climatology(tmax: xr.DataArray, train_years: slice,
                               q: float = 0.9, window: int = 15) -> xr.DataArray:
    """Percentile q di Tmax per giorno dell'anno, con finestra +/-window giorni.

    Ritorna DataArray (dayofyear, lat, lon). Usa solo gli anni in train_years.
    """
    train = tmax.sel(time=train_years)
    doy = train.time.dt.dayofyear
    # ponytail: loop sui 366 giorni, ~minuti su griglia 26x41; vettorizzare solo se serve
    thresholds = []
    for d in range(1, 367):
        # Distanza circolare sul calendario (gestisce il bordo dic/gen)
        dist = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))
        # isel invece di where(..., drop=True): seleziona gli stessi giorni ma senza
        # copiare l'intero array mascherato (e senza rischiare di far sparire le celle
        # tutte-NaN, cioe' il mare, dalla griglia).
        sample = train.isel(time=np.flatnonzero(np.asarray(dist) <= window))
        thresholds.append(sample.quantile(q, dim="time"))
    clim = xr.concat(thresholds, dim="dayofyear")
    clim["dayofyear"] = np.arange(1, 367)
    return clim.drop_vars("quantile")


def hot_days(tmax: xr.DataArray, clim: xr.DataArray) -> xr.DataArray:
    """Maschera booleana (time, lat, lon): Tmax sopra la soglia climatologica."""
    thr = clim.sel(dayofyear=tmax.time.dt.dayofyear)
    return (tmax > thr).drop_vars("dayofyear")


def heatwave_mask(hot: xr.DataArray, min_days: int = 3) -> xr.DataArray:
    """Tiene solo i giorni caldi che appartengono a run di >= min_days consecutivi."""
    arr = hot.values  # (time, lat, lon)
    out = np.zeros_like(arr, dtype=bool)
    nt = arr.shape[0]
    run_start = np.zeros(arr.shape[1:], dtype=int)
    for t in range(nt):
        run_start = np.where(arr[t], run_start, t + 1)
        run_len = t - run_start + 1
        long_enough = arr[t] & (run_len >= min_days)
        out[t] = long_enough
        # Retro-marca l'inizio della run appena diventa valida
        newly = long_enough & (run_len == min_days)
        if newly.any():
            for back in range(1, min_days):
                out[t - back] |= newly
    return xr.DataArray(out, coords=hot.coords, dims=hot.dims, name="heatwave")


def heatwave_events(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Da maschera booleana 1D (una cella) a lista di eventi (start_idx, length)."""
    events = []
    start = None
    for i, v in enumerate(mask_1d):
        if v and start is None:
            start = i
        elif not v and start is not None:
            events.append((start, i - start))
            start = None
    if start is not None:
        events.append((start, len(mask_1d) - start))
    return events


if __name__ == "__main__":
    # Self-check su dati sintetici: 2 anni, 1 cella, un'ondata di 5 giorni a luglio
    times = xr.date_range("2015-01-01", "2016-12-31", freq="D", use_cftime=False)
    t = np.asarray(times.dayofyear, dtype=float)
    base = 15 + 12 * np.sin(2 * np.pi * (t - 105) / 365.25)  # ciclo stagionale
    rng = np.random.default_rng(0)
    temp = base + rng.normal(0, 1, len(times))
    hw_days = (times >= np.datetime64("2016-07-10")) & (times <= np.datetime64("2016-07-14"))
    temp[hw_days] += 8  # ondata netta
    tmax = xr.DataArray(temp[:, None, None],
                        coords={"time": times, "lat": [41.5], "lon": [15.5]},
                        dims=("time", "lat", "lon"))

    clim = doy_percentile_climatology(tmax, train_years=slice("2015", "2015"))
    hw = heatwave_mask(hot_days(tmax, clim))
    detected = hw.sel(time=slice("2016-07-10", "2016-07-14")).values
    assert detected.all(), "ondata iniettata non rilevata"
    frac = float(hw.mean())
    assert frac < 0.2, f"troppi positivi: {frac:.2f}"
    ev = heatwave_events(hw.values[:, 0, 0])
    assert all(l >= 3 for _, l in ev), "evento piu' corto di 3 giorni"
    print(f"OK - giorni heatwave: {int(hw.sum())}, eventi: {len(ev)}, frazione positivi: {frac:.3f}")
