#!/usr/bin/env python3
"""Genera il payload retrospettivo della dashboard Capitanata.

La dashboard non esegue inferenza nel browser. Usa gli score per-riga salvati
dal full tuning omogeneo (job SLURM 1953), le soglie selezionate esclusivamente
su validation e il target osservato sul test 2018-2024. Il campo Z500 proviene
dai NetCDF ERA5 pressure-levels originali ed e' sottocampionato soltanto per la
resa interattiva.

Gli input pesanti non sono versionati e vanno forniti esplicitamente:

* NetCDF unificato Capitanata 1950-2024;
* directory ``prepared`` del benchmark omogeneo;
* directory ``full_tuning_frozen_grid`` con score e metadati;
* directory con i NetCDF annuali ERA5 Z500.

Output:
    src/visualization/data/capitanata_map_data.js
    src/visualization/data/capitanata_map_data.json
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for search_path in (
    REPO_ROOT,
    SRC_ROOT,
    SRC_ROOT / "data",
    SRC_ROOT / "evaluation",
    SRC_ROOT / "models",
):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

try:
    from src.evaluation.capitanata_protocol import HORIZON, LEAD_DAYS, load_feature_store
except ModuleNotFoundError:
    from capitanata_protocol import HORIZON, LEAD_DAYS, load_feature_store


DATA_DIR = REPO_ROOT / "data"
NC_PATH = DATA_DIR / "era5land_capitanata_1950_2024.nc"
PREPARED_DIR = DATA_DIR / "capitanata_prepared"
ARTIFACT_DIR = DATA_DIR / "capitanata_full_tuning"
Z500_DIR = DATA_DIR / "z500"
OUT_DIR = REPO_ROOT / "src" / "visualization" / "data"

G_STANDARD = 9.80665
EXPECTED_SPLIT = "test"
EXPECTED_SOURCE_SHA256 = "61b641da4b43e2b389cd506a9104ce7e8916d060e1cdd51cdc1619ca32e3aeeb"

MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "lstm": "LSTM",
    "cnn": "1D-CNN",
    "bilstm_attention": "BiLSTM + Attention",
}

KNOWN_TOWNS: list[tuple[str, float, float]] = [
    ("Foggia Centro", 41.46, 15.55),
    ("San Severo", 41.69, 15.38),
    ("Lucera", 41.50, 15.34),
    ("Manfredonia", 41.63, 15.92),
    ("Cerignola", 41.26, 15.90),
    ("Vieste", 41.88, 16.18),
    ("San Giovanni Rotondo", 41.70, 15.73),
    ("Monte Sant'Angelo", 41.71, 15.96),
    ("Apricena", 41.78, 15.44),
    ("Torremaggiore", 41.69, 15.29),
    ("Orta Nova", 41.33, 15.71),
    ("Troia", 41.36, 15.31),
    ("Ascoli Satriano", 41.20, 15.56),
    ("Bovino", 41.25, 15.34),
    ("Peschici", 41.95, 16.01),
    ("Mattinata", 41.71, 16.05),
    ("Zapponeta", 41.46, 15.96),
    ("Margherita di Savoia", 41.37, 16.15),
    ("Candela", 41.14, 15.51),
    ("Lesina", 41.86, 15.36),
]


def sha256_file(path: Path) -> str:
    """Calcola SHA-256 senza caricare il file intero in memoria."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_nearest_town(lat: float, lon: float, max_dist_deg: float = 0.055) -> str:
    """Restituisce il comune piu' vicino solo entro una tolleranza prudente."""
    best_name = f"Cella {lat:.2f}°N, {lon:.2f}°E"
    min_distance = float("inf")
    for name, town_lat, town_lon in KNOWN_TOWNS:
        distance = math.hypot(lat - town_lat, lon - town_lon)
        if distance < min_distance and distance <= max_dist_deg:
            min_distance = distance
            best_name = f"{name} ({lat:.2f}°N, {lon:.2f}°E)"
    return best_name


def encode_array(values: np.ndarray, dtype: str) -> dict[str, Any]:
    """Codifica un array numerico contiguo preservandone forma e byte esatti."""
    target_dtype = np.dtype(dtype)
    contiguous = np.ascontiguousarray(values, dtype=target_dtype)
    return {
        "encoding": "base64",
        "dtype": target_dtype.str,
        "shape": list(contiguous.shape),
        "data": base64.b64encode(contiguous.tobytes(order="C")).decode("ascii"),
    }


def decode_array(encoded: dict[str, Any]) -> np.ndarray:
    """Decodifica un array; usata dai test di round-trip e validazione."""
    raw = base64.b64decode(encoded["data"])
    return np.frombuffer(raw, dtype=np.dtype(encoded["dtype"])).reshape(encoded["shape"])


def _required_file(directory: Path, name: str) -> Path:
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Input richiesto non trovato: {path}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_metrics(path: Path) -> dict[str, dict[str, Any]]:
    """Carica le metriche canoniche all-year del test per i sei modelli."""
    result: dict[str, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            model = row["model"]
            if model not in MODEL_LABELS or row["split"] != "test" or row["scope"] != "all_year":
                continue
            result[model] = {
                "pr_auc": float(row["pr_auc"]),
                "roc_auc": float(row["roc_auc"]),
                "f1": float(row["f1"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "brier": float(row["brier"]),
                "brier_skill_score": float(row["brier_skill_score"]),
                "threshold": float(row["threshold"]),
            }
    missing = set(MODEL_LABELS) - set(result)
    if missing:
        raise ValueError(f"Metriche test mancanti per: {sorted(missing)}")
    return result


def _load_model_scores(
    artifact_dir: Path,
    total_dates: int,
    n_cells: int,
    selected_positions: np.ndarray,
) -> tuple[dict[str, Any], dict[str, float], dict[str, str]]:
    threshold_payload = _read_json(_required_file(artifact_dir, "selected_thresholds.json"))
    thresholds = threshold_payload.get("models", {})
    encoded_scores: dict[str, Any] = {}
    score_hashes: dict[str, str] = {}
    selected_thresholds: dict[str, float] = {}

    for model in MODEL_LABELS:
        score_path = _required_file(artifact_dir, f"scores_test_{model}.npy")
        scores = np.load(score_path, mmap_mode="r", allow_pickle=False)
        expected_rows = total_dates * n_cells
        if scores.shape != (expected_rows,) or scores.dtype != np.float32:
            raise ValueError(
                f"Score {model} incompatibili: shape={scores.shape}, dtype={scores.dtype}; "
                f"attesi ({expected_rows},) float32"
            )
        selected = np.asarray(scores.reshape(total_dates, n_cells)[selected_positions], dtype="<f4")
        if not np.isfinite(selected).all() or selected.min() < 0.0 or selected.max() > 1.0:
            raise ValueError(f"Score {model} fuori da [0, 1] o non finiti")
        if model not in thresholds:
            raise ValueError(f"Soglia validation mancante per {model}")
        selected_thresholds[model] = float(thresholds[model]["threshold"])
        encoded_scores[model] = encode_array(selected, "<f4")
        score_hashes[model] = sha256_file(score_path)

    return encoded_scores, selected_thresholds, score_hashes


def _normalise_z500_dataset(dataset: xr.Dataset) -> xr.Dataset:
    rename: dict[str, str] = {}
    for old, new in (("time", "valid_time"), ("lat", "latitude"), ("lon", "longitude")):
        if old in dataset.coords and new not in dataset.coords:
            rename[old] = new
    return dataset.rename(rename)


def _subsample_indices(size: int, stride: int) -> np.ndarray:
    indices = np.arange(0, size, stride, dtype=np.int32)
    if indices[-1] != size - 1:
        indices = np.append(indices, size - 1)
    return indices


def load_z500_grid(
    z500_dir: Path,
    target_dates: np.ndarray,
    stride: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Carica lo Z500 reale a t-3 e lo sottocampiona per la visualizzazione."""
    if stride <= 0:
        raise ValueError("z500_stride deve essere positivo")
    reference_dates = target_dates.astype("datetime64[D]") - np.timedelta64(LEAD_DAYS, "D")
    years = pd.DatetimeIndex(reference_dates).year.to_numpy()
    z_values: np.ndarray | None = None
    sampled_lats: np.ndarray | None = None
    sampled_lons: np.ndarray | None = None
    sources: list[dict[str, Any]] = []

    for year in np.unique(years):
        path = _required_file(z500_dir, f"era5_z500_{int(year)}.nc")
        output_positions = np.flatnonzero(years == year)
        wanted_dates = reference_dates[output_positions]
        with xr.open_dataset(path) as opened:
            dataset = _normalise_z500_dataset(opened)
            if "z" not in dataset:
                raise ValueError(f"Variabile 'z' mancante in {path}")
            field = dataset["z"]
            if "pressure_level" in field.dims:
                field = field.isel(pressure_level=0, drop=True)
            required_dims = {"valid_time", "latitude", "longitude"}
            if not required_dims.issubset(field.dims):
                raise ValueError(f"Dimensioni Z500 inattese in {path}: {field.dims}")
            available_dates = np.asarray(dataset["valid_time"].values).astype("datetime64[D]")
            date_indices = np.searchsorted(available_dates, wanted_dates)
            if (
                np.any(date_indices >= len(available_dates))
                or not np.array_equal(available_dates[date_indices], wanted_dates)
            ):
                raise ValueError(f"Date Z500 mancanti in {path}")

            lat_indices = _subsample_indices(dataset.sizes["latitude"], stride)
            lon_indices = _subsample_indices(dataset.sizes["longitude"], stride)
            current_lats = np.asarray(dataset["latitude"].values)[lat_indices].astype(np.float32)
            current_lons = np.asarray(dataset["longitude"].values)[lon_indices].astype(np.float32)
            if sampled_lats is None:
                sampled_lats, sampled_lons = current_lats, current_lons
                z_values = np.empty(
                    (len(target_dates), len(sampled_lats), len(sampled_lons)), dtype=np.int16
                )
            elif not (
                np.array_equal(sampled_lats, current_lats)
                and np.array_equal(sampled_lons, current_lons)
            ):
                raise ValueError(f"Griglia Z500 non coerente in {path}")

            sampled = field.isel(
                valid_time=xr.DataArray(date_indices, dims="sample"),
                latitude=xr.DataArray(lat_indices, dims="sampled_latitude"),
                longitude=xr.DataArray(lon_indices, dims="sampled_longitude"),
            ).transpose("sample", "sampled_latitude", "sampled_longitude")
            height_gpm = np.rint(np.asarray(sampled.values, dtype=np.float32) / G_STANDARD)
            if height_gpm.min() < 4500 or height_gpm.max() > 6500:
                raise ValueError(f"Z500 fuori range dopo conversione in {path}")
            assert z_values is not None
            z_values[output_positions] = height_gpm.astype(np.int16)
        sources.append({"file": path.name, "sha256": sha256_file(path)})

    assert z_values is not None and sampled_lats is not None and sampled_lons is not None
    lat_step = float(np.median(np.abs(np.diff(sampled_lats))))
    lon_step = float(np.median(np.abs(np.diff(sampled_lons))))
    grid = {
        "reference": "observed_at_t_minus_3",
        "units": "gpm",
        "source_resolution_degrees": 0.25,
        "visualization_stride": stride,
        "visualization_resolution_degrees": [round(lat_step, 4), round(lon_step, 4)],
        "lats": [round(float(value), 2) for value in sampled_lats],
        "lons": [round(float(value), 2) for value in sampled_lons],
        "values": encode_array(z_values, "<i2"),
    }
    return grid, sources


def build_key_events(
    target_dates: np.ndarray, targets: np.ndarray, limit: int = 5
) -> list[dict[str, Any]]:
    """Seleziona eventi test descrittivi dai target, senza nomi storici non verificati."""
    date_index = pd.DatetimeIndex(target_dates)
    positive_counts = targets.sum(axis=1).astype(int)
    summer_positions = np.flatnonzero(date_index.month.isin([6, 7, 8]))
    ranked = summer_positions[np.argsort(positive_counts[summer_positions])[::-1]]
    chosen: list[int] = []
    for position in ranked:
        if all(abs((date_index[position] - date_index[other]).days) >= 21 for other in chosen):
            chosen.append(int(position))
        if len(chosen) == max(1, limit - 1):
            break

    normal_candidates = summer_positions[np.argsort(positive_counts[summer_positions])]
    if len(normal_candidates):
        chosen.append(int(normal_candidates[0]))

    events = []
    for position in chosen:
        count = int(positive_counts[position])
        prevalence = count / targets.shape[1]
        date_string = date_index[position].strftime("%Y-%m-%d")
        if count == 0:
            title = f"Regime senza celle positive — {date_string}"
        else:
            title = f"Estensione osservata {prevalence:.0%} — {date_string}"
        events.append(
            {
                "date": date_string,
                "title": title,
                "desc": (
                    f"Target CTX90pct positivo in {count} celle "
                    f"su {targets.shape[1]} nel test."
                ),
                "split": EXPECTED_SPLIT,
            }
        )
    return events


def generate_map_dataset(
    start_year: int = 2018,
    end_year: int = 2024,
    nc_file: Path = NC_PATH,
    prepared_dir: Path = PREPARED_DIR,
    artifact_dir: Path = ARTIFACT_DIR,
    z500_dir: Path = Z500_DIR,
    z500_stride: int = 8,
    output_js: Path | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Costruisce il payload reale e retrospettivo per il test Capitanata."""
    if start_year > end_year:
        raise ValueError("start_year deve essere <= end_year")
    if not nc_file.is_file():
        raise FileNotFoundError(f"File NetCDF primario non trovato: {nc_file}")

    print(f"[1/5] Caricamento FeatureStore da {nc_file.name}...", flush=True)
    with warnings.catch_warnings():
        # Le celle marine mascherate hanno serie tutte NaN durante il calcolo
        # climatologico. Il protocollo le elimina poi dalla griglia modellata.
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        feature_store = load_feature_store(nc_file)
    n_cells = feature_store.n_cells

    all_target_dates = np.load(
        _required_file(prepared_dir, "target_dates_test.npy"), allow_pickle=False
    ).astype("datetime64[D]")
    all_targets = np.load(
        _required_file(prepared_dir, "y_test.npy"), mmap_mode="r", allow_pickle=False
    )
    prepared_lats = np.load(_required_file(prepared_dir, "cell_lat.npy"), allow_pickle=False)
    prepared_lons = np.load(_required_file(prepared_dir, "cell_lon.npy"), allow_pickle=False)
    if len(prepared_lats) != n_cells or len(prepared_lons) != n_cells:
        raise ValueError("Numero celle prepared incompatibile con il FeatureStore")
    if not (
        np.allclose(prepared_lats, feature_store.cell_lat, atol=1e-6)
        and np.allclose(prepared_lons, feature_store.cell_lon, atol=1e-6)
    ):
        raise ValueError("Ordine o coordinate delle celle non coincidono con il benchmark")
    if all_targets.shape != (len(all_target_dates) * n_cells,):
        raise ValueError("Shape di y_test incompatibile con date e celle")

    years = pd.DatetimeIndex(all_target_dates).year.to_numpy()
    selected_positions = np.flatnonzero((years >= start_year) & (years <= end_year))
    if not len(selected_positions):
        raise ValueError("Nessuna data test nell'intervallo richiesto")
    target_dates = all_target_dates[selected_positions]
    if not np.all(np.diff(target_dates).astype("timedelta64[D]") == np.timedelta64(1, "D")):
        raise ValueError("Le date target selezionate devono essere giornaliere e continue")

    feature_dates = feature_store.times.values.astype("datetime64[D]")
    target_indices = np.searchsorted(feature_dates, target_dates)
    if (
        np.any(target_indices >= len(feature_dates))
        or not np.array_equal(feature_dates[target_indices], target_dates)
    ):
        raise ValueError("Date target non allineate al FeatureStore")
    prepared_targets = np.asarray(all_targets).reshape(len(all_target_dates), n_cells)[
        selected_positions
    ]
    observed_targets = feature_store.heatwave[target_indices].astype(np.uint8)
    if not np.array_equal(prepared_targets, observed_targets):
        raise ValueError("Target della mappa diversi da y_test del benchmark")

    series_first = int(target_indices[0] - HORIZON)
    series_last = int(target_indices[-1])
    if series_first < 0:
        raise ValueError("Contesto temporale insufficiente prima del primo target")
    series_indices = np.arange(series_first, series_last + 1)
    series_dates = feature_dates[series_indices]
    target_series_offset = int(target_indices[0] - series_first)

    tmax_series = feature_store.features[0][series_indices]
    threshold_series = tmax_series - feature_store.features[6][series_indices]
    heatwave_series = feature_store.heatwave[series_indices].astype(np.uint8)

    print(
        f"[2/5] Serializzazione di {len(target_dates)} giorni e {n_cells} celle reali...",
        flush=True,
    )
    cells: list[dict[str, Any]] = []
    for cell_index in range(n_cells):
        lat = round(float(feature_store.cell_lat[cell_index]), 2)
        lon = round(float(feature_store.cell_lon[cell_index]), 2)
        cells.append(
            {
                "cell_id": cell_index,
                "name": find_nearest_town(lat, lon),
                "lat": lat,
                "lon": lon,
                "bounds": [
                    [round(lat - 0.05, 3), round(lon - 0.05, 3)],
                    [round(lat + 0.05, 3), round(lon + 0.05, 3)],
                ],
                "tmax": [round(float(value), 1) for value in tmax_series[:, cell_index]],
                "thr": [round(float(value), 1) for value in threshold_series[:, cell_index]],
                "hw": [int(value) for value in heatwave_series[:, cell_index]],
            }
        )

    print("[3/5] Caricamento score reali e soglie validation-only...", flush=True)
    model_scores, model_thresholds, score_hashes = _load_model_scores(
        artifact_dir, len(all_target_dates), n_cells, selected_positions
    )
    metrics = _load_metrics(_required_file(artifact_dir, "model_comparison_full_tuning.csv"))
    for model, threshold in model_thresholds.items():
        if not math.isclose(metrics[model]["threshold"], threshold, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Soglia incoerente fra artefatti per {model}")

    print("[4/5] Caricamento Z500 ERA5 reale a t-3...", flush=True)
    z500_grid, z500_sources = load_z500_grid(z500_dir, target_dates, stride=z500_stride)

    run_metadata = _read_json(_required_file(artifact_dir, "run_metadata.json"))
    winner = _read_json(_required_file(artifact_dir, "winner.json"))
    hyperparameters = _read_json(
        _required_file(artifact_dir, "selected_hyperparameters.json")
    ).get("models", {})
    data_protocol = _read_json(_required_file(prepared_dir, "data_protocol.json"))
    nc_sha256 = sha256_file(nc_file)
    if nc_sha256 != EXPECTED_SOURCE_SHA256:
        raise ValueError(f"SHA-256 NetCDF inatteso: {nc_sha256}")

    key_events = build_key_events(target_dates, observed_targets)
    payload: dict[str, Any] = {
        "metadata": {
            "schema_version": 2,
            "title": "ML4ClimateChange — diagnostica retrospettiva Capitanata",
            "mode": "retrospective_test_evaluation",
            "split": EXPECTED_SPLIT,
            "start_date": str(target_dates[0]),
            "end_date": str(target_dates[-1]),
            "n_dates": len(target_dates),
            "n_cells": n_cells,
            "series_start_date": str(series_dates[0]),
            "target_series_offset": target_series_offset,
            "look_back_days": 7,
            "input_offsets_days": list(range(-HORIZON, -LEAD_DAYS + 1)),
            "lead_days": LEAD_DAYS,
            "date_semantics": "target_date_t; model input ends at t-3",
            "scores_are_calibrated_probabilities": False,
            "score_warning": (
                "Score non calibrati: validi per ranking e soglia, "
                "non come frequenze attese."
            ),
            "models_available": list(MODEL_LABELS),
            "model_labels": MODEL_LABELS,
            "model_thresholds": model_thresholds,
            "winner": winner,
            "official_metrics": metrics,
            "selected_hyperparameters": hyperparameters,
            "run": {
                "slurm_job_id": run_metadata.get("slurm_job_id"),
                "git_revision": run_metadata.get("git_revision"),
                "completed_at_utc": run_metadata.get("completed_at_utc"),
                "experiment": run_metadata.get("experiment"),
            },
            "provenance": {
                "netcdf_file": nc_file.name,
                "netcdf_sha256": nc_sha256,
                "prepared_protocol_sha256": run_metadata.get("prepared_protocol_sha256"),
                "score_sha256": score_hashes,
                "z500_sources": z500_sources,
            },
            "data_protocol": data_protocol.get("protocol", {}),
            "domain_note": "Box 40-43°N, 14-17.5°E: Capitanata/Gargano e area circostante.",
        },
        "dates": [str(value) for value in target_dates],
        "series_dates": [str(value) for value in series_dates],
        "cells": cells,
        "model_scores": model_scores,
        "z500_grid": z500_grid,
        "key_events": key_events,
    }

    print("[5/5] Scrittura payload JS/JSON...", flush=True)
    if output_js is None:
        output_js = OUT_DIR / "capitanata_map_data.js"
    if output_json is None:
        output_json = OUT_DIR / "capitanata_map_data.json"
    output_js.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    compact_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    output_js.write_text(f"window.CAPITANATA_MAP_DATA = {compact_json};\n", encoding="utf-8")
    output_json.write_text(compact_json, encoding="utf-8")
    print(f"JavaScript: {output_js} ({output_js.stat().st_size / (1024 * 1024):.2f} MiB)")
    print(f"JSON:       {output_json} ({output_json.stat().st_size / (1024 * 1024):.2f} MiB)")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--nc-file", type=Path, default=NC_PATH)
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--z500-dir", type=Path, default=Z500_DIR)
    parser.add_argument(
        "--z500-stride",
        type=int,
        default=8,
        help="Sottocampionamento della griglia 0.25° (8 = circa 2°)",
    )
    parser.add_argument("--out-js", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_map_dataset(
        start_year=args.start_year,
        end_year=args.end_year,
        nc_file=args.nc_file,
        prepared_dir=args.prepared_dir,
        artifact_dir=args.artifact_dir,
        z500_dir=args.z500_dir,
        z500_stride=args.z500_stride,
        output_js=args.out_js,
        output_json=args.out_json,
    )


if __name__ == "__main__":
    main()
