"""Protocollo dati riproducibile per il benchmark omogeneo sulla Capitanata.

Il modulo contiene soltanto preparazione dei dati. Addestramento, tuning e
valutazione sono volutamente separati per poter riusare esattamente le stesse
matrici e gli stessi indici con tutti i modelli.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr

try:
    from src.data.labels import doy_percentile_climatology, heatwave_mask, hot_days
except ModuleNotFoundError:
    try:
        from data.labels import doy_percentile_climatology, heatwave_mask, hot_days
    except ModuleNotFoundError:
        from labels import doy_percentile_climatology, heatwave_mask, hot_days


SEED = 42
LOOK_BACK = 7
LEAD_DAYS = 3
HORIZON = LOOK_BACK - 1 + LEAD_DAYS
TRAIN_END = 2010
VALIDATION_END = 2017
FEATURE_NAMES = (
    "tmax",
    "tmin",
    "tmean",
    "trange",
    "tmax_anom",
    "tmean_anom",
    "heat_margin",
    "z500_anom",
    "sin_doy",
    "cos_doy",
)


@dataclass(frozen=True)
class FeatureStore:
    """Feature giornaliere e target, prima della costruzione delle finestre."""

    times: pd.DatetimeIndex
    features: tuple[np.ndarray, ...]
    heatwave: np.ndarray
    cell_lat: np.ndarray
    cell_lon: np.ndarray

    @property
    def n_times(self) -> int:
        return len(self.times)

    @property
    def n_cells(self) -> int:
        return self.heatwave.shape[1]


def _normalise_dataset(ds: xr.Dataset) -> xr.Dataset:
    rename = {}
    for old, new in (
        ("valid_time", "time"),
        ("latitude", "lat"),
        ("longitude", "lon"),
    ):
        if old in ds.coords:
            rename[old] = new
    ds = ds.rename(rename)
    missing = {"time", "lat", "lon", "tmax", "tmin", "tmean"} - set(
        ds.coords
    ) - set(ds.data_vars)
    if missing:
        raise ValueError(f"Dataset incompleto; variabili/coordinate mancanti: {sorted(missing)}")
    return ds.sortby("time")


def _to_celsius(data: xr.DataArray) -> xr.DataArray:
    """Converte temperature ERA5 in K, ma accetta anche input gia' in Celsius."""
    finite = np.asarray(data.values)[np.isfinite(data.values)]
    if finite.size == 0:
        raise ValueError(f"La variabile {data.name!r} non contiene valori finiti")
    return data - 273.15 if float(np.median(finite)) > 100.0 else data


def _doy_anomaly(values: np.ndarray, doy: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Anomalia rispetto alla media del singolo DOY calcolata solo sul train."""
    result = np.empty_like(values, dtype=np.float32)
    for day in range(1, 367):
        use = (doy == day) & train_mask
        apply = doy == day
        if not use.any():
            raise ValueError(f"Nessun giorno {day} disponibile nel periodo di train")
        result[apply] = values[apply] - np.nanmean(values[use], axis=0)
    return result


def load_feature_store(
    data_path: str | Path,
    train_end: int = TRAIN_END,
    climatology_window_radius: int = 15,
) -> FeatureStore:
    """Carica il NetCDF e calcola target e dieci feature senza leakage.

    ``climatology_window_radius=15`` corrisponde alla finestra climatologica
    approvata di 31 giorni (giorno centrale + 15 giorni per lato).
    """
    with xr.open_dataset(data_path) as opened:
        ds = _normalise_dataset(opened)
        times = pd.DatetimeIndex(pd.to_datetime(ds.time.values))
        if not times.is_monotonic_increasing or times.has_duplicates:
            raise ValueError("La coordinata temporale deve essere ordinata e senza duplicati")
        if len(times) < 2 or not np.all(np.diff(times.values).astype("timedelta64[D]") == 1):
            raise ValueError("Il dataset deve avere frequenza giornaliera senza buchi")

        tmax_da = _to_celsius(ds["tmax"]).transpose("time", "lat", "lon")
        tmin_da = _to_celsius(ds["tmin"]).transpose("time", "lat", "lon")
        tmean_da = _to_celsius(ds["tmean"]).transpose("time", "lat", "lon")

        climatology = doy_percentile_climatology(
            tmax_da,
            slice(None, str(train_end)),
            q=0.9,
            window=climatology_window_radius,
        )
        threshold_da = climatology.sel(dayofyear=tmax_da.time.dt.dayofyear).drop_vars(
            "dayofyear"
        )
        heatwave_da = heatwave_mask(hot_days(tmax_da, climatology))

        stacked = xr.Dataset(
            {
                "tmax": tmax_da,
                "tmin": tmin_da,
                "tmean": tmean_da,
                "threshold": threshold_da,
                "heatwave": heatwave_da,
            }
        ).stack(cell=("lat", "lon"))

        def matrix(name: str) -> np.ndarray:
            return np.asarray(stacked[name].transpose("time", "cell").values)

        tmax_all = matrix("tmax")
        tmin_all = matrix("tmin")
        tmean_all = matrix("tmean")
        land = (
            np.isfinite(tmax_all).all(axis=0)
            & np.isfinite(tmin_all).all(axis=0)
            & np.isfinite(tmean_all).all(axis=0)
        )
        if not land.any():
            raise ValueError("Nessuna cella terrestre valida trovata")

        tmax = tmax_all[:, land].astype(np.float32, copy=False)
        tmin = tmin_all[:, land].astype(np.float32, copy=False)
        tmean = tmean_all[:, land].astype(np.float32, copy=False)
        threshold = matrix("threshold")[:, land].astype(np.float32, copy=False)
        heatwave = matrix("heatwave")[:, land].astype(bool, copy=False)
        cell_lat = np.asarray(stacked["lat"].values)[land].astype(np.float32)
        cell_lon = np.asarray(stacked["lon"].values)[land].astype(np.float32)

        if "z500" not in ds:
            raise ValueError("La feature z500 richiesta dal protocollo non e' presente")
        z500_da = ds["z500"]
        if set(("lat", "lon")).issubset(z500_da.dims):
            z500_all = np.asarray(
                z500_da.transpose("time", "lat", "lon").stack(cell=("lat", "lon")).values
            )
            z500 = z500_all[:, land].astype(np.float32, copy=False)
        else:
            z500_1d = np.asarray(z500_da.transpose("time").values, dtype=np.float32)
            z500 = np.broadcast_to(z500_1d[:, None], tmax.shape)

    years = times.year.to_numpy()
    train_mask = years <= train_end
    if not train_mask.any() or train_mask.all():
        raise ValueError("Il dataset non attraversa il confine train/validation richiesto")
    doy = times.dayofyear.to_numpy()
    tmax_anom = _doy_anomaly(tmax, doy, train_mask)
    tmean_anom = _doy_anomaly(tmean, doy, train_mask)
    z500_anom = _doy_anomaly(z500, doy, train_mask)
    sin_doy = np.broadcast_to(
        np.sin(2 * np.pi * doy / 365.25).astype(np.float32)[:, None], tmax.shape
    )
    cos_doy = np.broadcast_to(
        np.cos(2 * np.pi * doy / 365.25).astype(np.float32)[:, None], tmax.shape
    )

    features = (
        tmax,
        tmin,
        tmean,
        tmax - tmin,
        tmax_anom,
        tmean_anom,
        tmax - threshold,
        z500_anom,
        sin_doy,
        cos_doy,
    )
    for name, values in zip(FEATURE_NAMES, features, strict=True):
        if values.shape != heatwave.shape or not np.isfinite(values).all():
            raise ValueError(f"Feature {name!r} non valida: shape={values.shape}")

    return FeatureStore(times, features, heatwave, cell_lat, cell_lon)


def target_indices_by_split(
    times: pd.DatetimeIndex,
    train_end: int = TRAIN_END,
    validation_end: int = VALIDATION_END,
    horizon: int = HORIZON,
) -> dict[str, np.ndarray]:
    """Indici dei target; validation e test partono senza giorni saltati."""
    years = times.year.to_numpy()
    eligible = np.arange(len(times), dtype=np.int32)
    eligible = eligible[eligible >= horizon]
    result = {
        "train": eligible[years[eligible] <= train_end],
        "validation": eligible[
            (years[eligible] > train_end) & (years[eligible] <= validation_end)
        ],
        "test": eligible[years[eligible] > validation_end],
    }
    if any(len(indices) == 0 for indices in result.values()):
        raise ValueError("Uno o piu' split temporali sono vuoti")
    return result


def sample_stratified_row_ids(
    target_indices: np.ndarray,
    times: pd.DatetimeIndex,
    labels: np.ndarray,
    sample_size: int,
    seed: int = SEED,
) -> np.ndarray:
    """Campiona righe per anno e classe preservandone le proporzioni naturali."""
    n_cells = labels.shape[1]
    total = len(target_indices) * n_cells
    if sample_size <= 0 or sample_size > total:
        raise ValueError(f"sample_size deve essere in [1, {total}]")
    years = times.year.to_numpy()[target_indices]
    strata: list[tuple[int, int, int, np.ndarray]] = []
    for year in np.unique(years):
        positions = np.flatnonzero(years == year)
        year_labels = labels[target_indices[positions]].reshape(-1)
        for label in (0, 1):
            candidates = np.flatnonzero(year_labels == label)
            if candidates.size:
                strata.append((int(year), label, candidates.size, positions))

    counts = np.asarray([item[2] for item in strata], dtype=np.int64)
    exact = sample_size * counts / counts.sum()
    allocation = np.floor(exact).astype(int)
    remainder = sample_size - int(allocation.sum())
    if remainder:
        order = np.argsort(-(exact - allocation), kind="stable")
        allocation[order[:remainder]] += 1

    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for (_, label, _, positions), take in zip(strata, allocation, strict=True):
        if take == 0:
            continue
        local_labels = labels[target_indices[positions]].reshape(-1)
        candidates = np.flatnonzero(local_labels == label)
        chosen = rng.choice(candidates, size=take, replace=False)
        day_within_year, cell = np.divmod(chosen, n_cells)
        target_position = positions[day_within_year]
        selected.append(target_position.astype(np.int64) * n_cells + cell)

    row_ids = np.concatenate(selected).astype(np.int64, copy=False)
    rng.shuffle(row_ids)
    if len(row_ids) != sample_size or len(np.unique(row_ids)) != sample_size:
        raise RuntimeError("Campionamento stratificato non valido")
    return row_ids


def materialize_rows(
    store: FeatureStore,
    target_indices: np.ndarray,
    row_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Materializza un insieme arbitrario di righe in forma piatta 7 x 10."""
    target_position, cells = np.divmod(np.asarray(row_ids), store.n_cells)
    targets = target_indices[target_position]
    starts = targets - HORIZON
    input_times = starts[:, None] + np.arange(LOOK_BACK, dtype=np.int32)
    X = np.empty((len(row_ids), LOOK_BACK, len(FEATURE_NAMES)), dtype=np.float32)
    for feature_index, feature in enumerate(store.features):
        X[:, :, feature_index] = feature[input_times, cells[:, None]]
    y = store.heatwave[targets, cells].astype(np.uint8)
    return X.reshape(len(row_ids), -1), y


def materialize_full_split(
    store: FeatureStore,
    target_indices: np.ndarray,
    x_path: str | Path,
    y_path: str | Path,
    chunk_days: int = 64,
) -> None:
    """Scrive uno split completo come file ``.npy`` memory-mapped."""
    n_rows = len(target_indices) * store.n_cells
    n_columns = LOOK_BACK * len(FEATURE_NAMES)
    X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=(n_rows, n_columns))
    y = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.uint8, shape=(n_rows,))
    offsets = np.arange(LOOK_BACK, dtype=np.int32)
    for first in range(0, len(target_indices), chunk_days):
        last = min(first + chunk_days, len(target_indices))
        targets = target_indices[first:last]
        input_times = targets[:, None] - HORIZON + offsets[None, :]
        block = np.empty(
            (len(targets), store.n_cells, LOOK_BACK, len(FEATURE_NAMES)),
            dtype=np.float32,
        )
        for feature_index, feature in enumerate(store.features):
            block[:, :, :, feature_index] = np.transpose(feature[input_times], (0, 2, 1))
        row_start = first * store.n_cells
        row_end = last * store.n_cells
        X[row_start:row_end] = block.reshape(row_end - row_start, n_columns)
        y[row_start:row_end] = store.heatwave[targets].reshape(-1)
    X.flush()
    y.flush()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, payload: object) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def split_summary(
    store: FeatureStore,
    split_targets: dict[str, np.ndarray],
) -> dict[str, dict[str, object]]:
    summary = {}
    for name, targets in split_targets.items():
        target_labels = store.heatwave[targets]
        summary[name] = {
            "first_target": store.times[targets[0]].strftime("%Y-%m-%d"),
            "last_target": store.times[targets[-1]].strftime("%Y-%m-%d"),
            "n_target_days": int(len(targets)),
            "n_rows": int(target_labels.size),
            "n_positive": int(target_labels.sum()),
            "prevalence": float(target_labels.mean()),
        }
    return summary


def ensure_absent(paths: Iterable[str | Path]) -> None:
    existing = [str(path) for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError(
            "Rifiuto di sovrascrivere artefatti esistenti: " + ", ".join(existing)
        )
