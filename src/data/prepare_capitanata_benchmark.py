#!/usr/bin/env python3
"""Prepara matrici comuni per i benchmark ridotto e completo."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.evaluation.capitanata_protocol import (  # noqa: E402
        FEATURE_NAMES,
        HORIZON,
        LEAD_DAYS,
        LOOK_BACK,
        SEED,
        TRAIN_END,
        VALIDATION_END,
        ensure_absent,
        load_feature_store,
        materialize_full_split,
        materialize_rows,
        sample_stratified_row_ids,
        sha256_file,
        split_summary,
        target_indices_by_split,
        write_json,
    )
except ModuleNotFoundError:
    from capitanata_protocol import (  # noqa: E402
        FEATURE_NAMES,
        HORIZON,
        LEAD_DAYS,
        LOOK_BACK,
        SEED,
        TRAIN_END,
        VALIDATION_END,
        ensure_absent,
        load_feature_store,
        materialize_full_split,
        materialize_rows,
        sample_stratified_row_ids,
        sha256_file,
        split_summary,
        target_indices_by_split,
        write_json,
    )


def git_revision() -> str | None:
    if os.environ.get("ML4CC_GIT_REVISION"):
        return os.environ["ML4CC_GIT_REVISION"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_reduced(store, targets, output_dir: Path, sample_size: int) -> dict:
    files = {
        "X_train": output_dir / "X_train_reduced.npy",
        "y_train": output_dir / "y_train_reduced.npy",
        "sample_row_ids": output_dir / "sample_row_ids.npy",
    }
    ensure_absent(files.values())
    row_ids = sample_stratified_row_ids(
        targets["train"], store.times, store.heatwave, sample_size, seed=SEED
    )
    X, y = materialize_rows(store, targets["train"], row_ids)
    np.save(files["X_train"], X, allow_pickle=False)
    np.save(files["y_train"], y, allow_pickle=False)
    np.save(files["sample_row_ids"], row_ids, allow_pickle=False)
    return {
        "sample_size": int(sample_size),
        "sample_seed": SEED,
        "sample_prevalence": float(y.mean()),
        "files": {name: path.name for name, path in files.items()},
    }


def save_full_train(store, targets, output_dir: Path) -> dict:
    x_path = output_dir / "X_train_full.npy"
    y_path = output_dir / "y_train_full.npy"
    ensure_absent((x_path, y_path))
    materialize_full_split(store, targets["train"], x_path, y_path)
    return {
        "files": {"X_train": x_path.name, "y_train": y_path.name},
        "n_rows": int(len(targets["train"]) * store.n_cells),
    }


def save_evaluation_splits(store, targets, output_dir: Path) -> dict:
    train_doy = store.times.dayofyear.to_numpy()[targets["train"]]
    train_labels = store.heatwave[targets["train"]]
    climatology_rate = np.zeros(367, dtype=np.float32)
    for day in range(1, 367):
        use = train_doy == day
        if not use.any():
            raise ValueError(f"Nessun target di train per il giorno dell'anno {day}")
        climatology_rate[day] = train_labels[use].mean()

    result = {}
    for split in ("validation", "test"):
        x_path = output_dir / f"X_{split}.npy"
        y_path = output_dir / f"y_{split}.npy"
        target_path = output_dir / f"target_indices_{split}.npy"
        date_path = output_dir / f"target_dates_{split}.npy"
        persistence_path = output_dir / f"baseline_persistence_{split}.npy"
        climatology_path = output_dir / f"baseline_climatology_{split}.npy"
        ensure_absent(
            (x_path, y_path, target_path, date_path, persistence_path, climatology_path)
        )
        materialize_full_split(store, targets[split], x_path, y_path)
        np.save(target_path, targets[split], allow_pickle=False)
        np.save(
            date_path,
            store.times.values[targets[split]].astype("datetime64[D]"),
            allow_pickle=False,
        )
        persistence = store.heatwave[targets[split] - LEAD_DAYS].reshape(-1).astype(np.float32)
        climatology = np.repeat(
            climatology_rate[store.times.dayofyear.to_numpy()[targets[split]]],
            store.n_cells,
        )
        np.save(persistence_path, persistence, allow_pickle=False)
        np.save(climatology_path, climatology, allow_pickle=False)
        result[split] = {
            "X": x_path.name,
            "y": y_path.name,
            "target_indices": target_path.name,
            "target_dates": date_path.name,
            "baseline_persistence": persistence_path.name,
            "baseline_climatology": climatology_path.name,
        }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("reduced", "full", "both"), default="both")
    parser.add_argument("--sample-size", type=int, default=50_000)
    parser.add_argument("--train-end", type=int, default=TRAIN_END)
    parser.add_argument("--validation-end", type=int, default=VALIDATION_END)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Caricamento e calcolo feature da {args.data}", flush=True)
    store = load_feature_store(args.data, train_end=args.train_end)
    targets = target_indices_by_split(
        store.times, train_end=args.train_end, validation_end=args.validation_end
    )

    metadata_path = args.output_dir / "data_protocol.json"
    cell_lat_path = args.output_dir / "cell_lat.npy"
    cell_lon_path = args.output_dir / "cell_lon.npy"
    ensure_absent((metadata_path, cell_lat_path, cell_lon_path))
    evaluation_files = save_evaluation_splits(store, targets, args.output_dir)
    modes = {}
    if args.mode in ("reduced", "both"):
        print(f"Preparazione campione stratificato da {args.sample_size:,} righe", flush=True)
        modes["reduced"] = save_reduced(store, targets, args.output_dir, args.sample_size)
    if args.mode in ("full", "both"):
        print("Preparazione train completo", flush=True)
        modes["full"] = save_full_train(store, targets, args.output_dir)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": git_revision(),
        "hostname": platform.node(),
        "python": sys.version,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "source": {
            "path": str(args.data.resolve()),
            "size_bytes": args.data.stat().st_size,
            "sha256": sha256_file(args.data),
        },
        "protocol": {
            "target": "CTX90pct, climatologia train-only con finestra mobile di 31 giorni",
            "percentile": 0.9,
            "climatology_window_radius_days": 15,
            "minimum_consecutive_hot_days": 3,
            "look_back_days": LOOK_BACK,
            "lead_days": LEAD_DAYS,
            "horizon_index_offset": HORIZON,
            "train_end_year": args.train_end,
            "validation_end_year": args.validation_end,
            "feature_names": list(FEATURE_NAMES),
            "flatten_order": "time-major, cell, look_back, feature",
        },
        "grid": {
            "n_cells": store.n_cells,
            "lat_min": float(store.cell_lat.min()),
            "lat_max": float(store.cell_lat.max()),
            "lon_min": float(store.cell_lon.min()),
            "lon_max": float(store.cell_lon.max()),
        },
        "splits": split_summary(store, targets),
        "evaluation_files": evaluation_files,
        "modes": modes,
    }
    write_json(metadata_path, metadata)
    np.save(cell_lat_path, store.cell_lat, allow_pickle=False)
    np.save(cell_lon_path, store.cell_lon, allow_pickle=False)
    print(json.dumps(metadata["splits"], indent=2), flush=True)
    print(f"Protocollo salvato in {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
