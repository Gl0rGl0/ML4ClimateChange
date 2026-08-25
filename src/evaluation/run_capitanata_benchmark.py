#!/usr/bin/env python3
"""Tuning, training e valutazione omogenei dei modelli sulla Capitanata."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.models.capitanata_models import (  # noqa: E402
        DEEP_MODELS,
        HAS_TORCH,
        MODEL_LABELS,
        configure_torch_threads,
        metric_values,
        optimal_f1_threshold,
        predict_sklearn_scores,
        predict_torch_scores,
        seed_everything,
        torch_artifact,
        train_torch_model,
    )
    from src.evaluation.capitanata_protocol import FEATURE_NAMES, LOOK_BACK, SEED, sha256_file, write_json  # noqa: E402
except ModuleNotFoundError:
    from capitanata_models import (  # noqa: E402
        DEEP_MODELS,
        HAS_TORCH,
        MODEL_LABELS,
        configure_torch_threads,
        metric_values,
        optimal_f1_threshold,
        predict_sklearn_scores,
        predict_torch_scores,
        seed_everything,
        torch_artifact,
        train_torch_model,
    )
    from capitanata_protocol import FEATURE_NAMES, LOOK_BACK, SEED, sha256_file, write_json  # noqa: E402


REDUCED_MODELS = tuple(MODEL_LABELS)
FULL_MODELS = tuple(model for model in MODEL_LABELS if model != "svm_rbf")
FULL_EXPERIMENTS = frozenset(("full", "full_tuning"))
TUNING_GRIDS = {
    "logreg": [
        {"C": 0.3},
        {"C": 1.0},
        {"C": 3.0},
    ],
    "decision_tree": [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth in (5, 10, None)
        for leaf in (1, 20)
    ],
    "random_forest": [
        {"max_depth": depth, "min_samples_leaf": leaf, "n_estimators": 100}
        for depth in (10, None)
        for leaf in (1, 20)
    ],
    "svm_rbf": [
        {"C": 1.0, "gamma": "scale"},
        {"C": 10.0, "gamma": "scale"},
    ],
    "lstm": [
        {
            "hidden_dim": 32,
            "num_layers": 1,
            "dropout": 0.1,
            "learning_rate": 0.003,
        },
        {
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.2,
            "learning_rate": 0.001,
        },
    ],
    "cnn": [
        {"hidden_dim": 32, "dropout": 0.2, "learning_rate": 0.003},
        {"hidden_dim": 64, "dropout": 0.2, "learning_rate": 0.001},
    ],
    "bilstm_attention": [
        {"hidden_dim": 32, "dropout": 0.2, "learning_rate": 0.003},
        {"hidden_dim": 64, "dropout": 0.2, "learning_rate": 0.001},
    ],
}


def allocated_cpus() -> int:
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--experiment", choices=("reduced", "full", "full_tuning"), required=True
    )
    parser.add_argument(
        "--models",
        help="Lista separata da virgole; default: tutti (SVM esclusa nei run full)",
    )
    parser.add_argument(
        "--hyperparameters-from",
        type=Path,
        help=(
            "selected_hyperparameters.json del benchmark ridotto; obbligatorio "
            "soltanto per full"
        ),
    )
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--inference-batch-size", type=int, default=16_384)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--bootstrap", type=int, default=0)
    return parser.parse_args()


def revision() -> str | None:
    if os.environ.get("ML4CC_GIT_REVISION"):
        return os.environ["ML4CC_GIT_REVISION"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def create_model(name: str, config: dict):
    common = {"class_weight": "balanced", "random_state": SEED}
    if name == "logreg":
        return LogisticRegression(
            C=float(config["C"]), solver="lbfgs", max_iter=1000, **common
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=config["max_depth"],
            min_samples_leaf=int(config["min_samples_leaf"]),
            **common,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(config["n_estimators"]),
            max_depth=config["max_depth"],
            min_samples_leaf=int(config["min_samples_leaf"]),
            n_jobs=allocated_cpus(),
            **common,
        )
    if name == "svm_rbf":
        base = SVC(
            C=float(config["C"]),
            gamma=config["gamma"],
            kernel="rbf",
            cache_size=4096,
            **common,
        )
        return CalibratedClassifierCV(
            base,
            method="sigmoid",
            cv=3,
            ensemble=False,
            # Sul cluster i processi loky usati per parallelizzare i tre fold
            # hanno perso i semafori POSIX e sono terminati. Il percorso
            # seriale e' piu' lento, ma riproducibile e con memoria prevedibile.
            n_jobs=1,
        )
    raise ValueError(f"Modello sklearn sconosciuto: {name}")


def scaled_memmap(source: np.ndarray, destination: Path, scaler: StandardScaler) -> np.ndarray:
    expected_shape = tuple(source.shape)
    if destination.exists():
        cached = np.load(destination, mmap_mode="r")
        if tuple(cached.shape) != expected_shape or cached.dtype != np.float32:
            raise ValueError(f"Cache scalata incompatibile: {destination}")
        return cached
    target = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.float32, shape=expected_shape
    )
    chunk_size = 250_000
    for first in range(0, len(source), chunk_size):
        last = min(first + chunk_size, len(source))
        target[first:last] = scaler.transform(source[first:last]).astype(np.float32, copy=False)
    target.flush()
    return np.load(destination, mmap_mode="r")


def training_data_mode(experiment: str) -> str:
    """Mappa il tipo di esperimento sulla matrice train materializzata."""
    if experiment == "reduced":
        return "reduced"
    if experiment in FULL_EXPERIMENTS:
        return "full"
    raise ValueError(f"Esperimento sconosciuto: {experiment!r}")


def load_protocol(prepared_dir: Path, data_mode: str):
    protocol_path = prepared_dir / "data_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if data_mode not in protocol["modes"]:
        raise ValueError(f"I dati preparati non contengono la modalita' {data_mode!r}")
    train_files = protocol["modes"][data_mode]["files"]
    arrays = {
        "X_train": np.load(prepared_dir / train_files["X_train"], mmap_mode="r"),
        "y_train": np.load(prepared_dir / train_files["y_train"], mmap_mode="r"),
    }
    for split in ("validation", "test"):
        files = protocol["evaluation_files"][split]
        arrays[f"X_{split}"] = np.load(prepared_dir / files["X"], mmap_mode="r")
        arrays[f"y_{split}"] = np.load(prepared_dir / files["y"], mmap_mode="r")
        arrays[f"dates_{split}"] = np.load(prepared_dir / files["target_dates"])
        arrays[f"persistence_{split}"] = np.load(
            prepared_dir / files["baseline_persistence"], mmap_mode="r"
        )
        arrays[f"climatology_{split}"] = np.load(
            prepared_dir / files["baseline_climatology"], mmap_mode="r"
        )
    return protocol, protocol_path, arrays


def selected_configs(args: argparse.Namespace, models: tuple[str, ...]) -> dict[str, list[dict]]:
    if args.experiment in ("reduced", "full_tuning"):
        return {model: [dict(config) for config in TUNING_GRIDS[model]] for model in models}
    if args.hyperparameters_from is None:
        raise ValueError("--hyperparameters-from e' obbligatorio per l'esperimento full")
    selected = json.loads(args.hyperparameters_from.read_text(encoding="utf-8"))["models"]
    missing = [model for model in models if model not in selected]
    if missing:
        raise ValueError(f"Iperparametri mancanti per: {missing}")
    return {model: [selected[model]["parameters"]] for model in models}


def all_year_and_jja_rows(
    model: str,
    split: str,
    y: np.ndarray,
    scores: np.ndarray,
    dates: np.ndarray,
    n_cells: int,
    threshold: float,
    climatology: np.ndarray,
    include_fixed_reference: bool = True,
) -> list[dict]:
    rows = []
    months = pd.DatetimeIndex(dates).month.to_numpy()
    jja = np.repeat(np.isin(months, (6, 7, 8)), n_cells)
    for scope, mask in (("all_year", np.ones(len(y), dtype=bool)), ("JJA", jja)):
        threshold_choices = [("validation_max_f1", threshold)]
        if include_fixed_reference:
            threshold_choices.append(("fixed_0.5", 0.5))
        for threshold_source, current_threshold in threshold_choices:
            values = metric_values(
                y[mask], scores[mask], current_threshold, climatology[mask]
            )
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS.get(model, model),
                    "split": split,
                    "scope": scope,
                    "threshold_source": threshold_source,
                    "n_rows": int(mask.sum()),
                    "prevalence": float(y[mask].mean()),
                    **values,
                }
            )
    return rows


def baseline_rows(arrays: dict, protocol: dict) -> list[dict]:
    n_cells = int(protocol["grid"]["n_cells"])
    rows = []
    for split in ("validation", "test"):
        y = arrays[f"y_{split}"]
        dates = arrays[f"dates_{split}"]
        climatology = arrays[f"climatology_{split}"]
        for name, scores in (
            ("persistence", arrays[f"persistence_{split}"]),
            ("climatology", climatology),
            ("majority", np.zeros(len(y), dtype=np.float32)),
        ):
            rows.extend(
                all_year_and_jja_rows(
                    name,
                    split,
                    y,
                    scores,
                    dates,
                    n_cells,
                    0.5,
                    climatology,
                    include_fixed_reference=False,
                )
            )
            for row in rows[-2:]:
                if row["model"] == name and row["split"] == split:
                    row["threshold_source"] = "baseline_rule"
    return rows


def write_metric_tables(
    metric_rows: list[dict], models: tuple[str, ...], output_dir: Path, experiment: str
) -> None:
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    comparison = metrics[
        metrics["model"].isin(models)
        & (metrics["split"] == "test")
        & (metrics["scope"] == "all_year")
        & (metrics["threshold_source"] == "validation_max_f1")
    ].copy()
    comparison.to_csv(output_dir / f"model_comparison_{experiment}.csv", index=False)


def save_reliability(y: np.ndarray, scores: np.ndarray, output_dir: Path) -> None:
    observed, predicted = calibration_curve(y, scores, n_bins=10, strategy="quantile")
    pd.DataFrame(
        {"mean_predicted_probability": predicted, "observed_frequency": observed}
    ).to_csv(output_dir / "winner_reliability.csv", index=False)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], "--", color="0.5", label="calibrazione perfetta")
    axis.plot(predicted, observed, marker="o", label="modello vincitore")
    axis.set(xlabel="Probabilita' prevista", ylabel="Frequenza osservata", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "winner_reliability.png", dpi=180)
    plt.close(figure)


def bootstrap_winner(
    y: np.ndarray,
    scores: np.ndarray,
    climatology: np.ndarray,
    dates: np.ndarray,
    n_cells: int,
    threshold: float,
    repetitions: int,
) -> dict:
    years = pd.DatetimeIndex(dates).year.to_numpy()
    unique_years = np.unique(years)
    y_days = y.reshape(len(dates), n_cells)
    score_days = scores.reshape(len(dates), n_cells)
    climate_days = climatology.reshape(len(dates), n_cells)
    rng = np.random.default_rng(SEED)
    samples = {name: [] for name in ("f1", "pr_auc", "roc_auc", "brier_skill_score")}
    for index in range(repetitions):
        chosen_years = rng.choice(unique_years, size=len(unique_years), replace=True)
        positions = np.concatenate([np.flatnonzero(years == year) for year in chosen_years])
        values = metric_values(
            y_days[positions].reshape(-1),
            score_days[positions].reshape(-1),
            threshold,
            climate_days[positions].reshape(-1),
        )
        for name in samples:
            samples[name].append(values[name])
        if (index + 1) % 100 == 0:
            print(f"    bootstrap {index + 1}/{repetitions}", flush=True)
    return {
        name: {
            "lower_95": float(np.percentile(values, 2.5)),
            "upper_95": float(np.percentile(values, 97.5)),
        }
        for name, values in samples.items()
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    metadata_path = args.output_dir / "run_metadata.json"
    metadata = {
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "git_revision": revision(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch_available": HAS_TORCH,
    }
    write_json(metadata_path, metadata)
    try:
        configure_torch_threads()
        seed_everything(SEED)
        defaults = REDUCED_MODELS if args.experiment == "reduced" else FULL_MODELS
        models = (
            tuple(part.strip() for part in args.models.split(",") if part.strip())
            if args.models
            else defaults
        )
        unknown = set(models) - set(MODEL_LABELS)
        if unknown:
            raise ValueError(f"Modelli sconosciuti: {sorted(unknown)}")
        if args.experiment in FULL_EXPERIMENTS and "svm_rbf" in models:
            raise ValueError("SVM e' ammessa soltanto nel benchmark ridotto")
        if set(models) & DEEP_MODELS and not HAS_TORCH:
            raise RuntimeError("I modelli deep richiesti necessitano di PyTorch")

        data_mode = training_data_mode(args.experiment)
        protocol, protocol_path, arrays = load_protocol(args.prepared_dir, data_mode)
        configs = selected_configs(args, models)
        write_json(
            args.output_dir / "tuning_protocol.json",
            {
                "experiment": args.experiment,
                "training_data_mode": data_mode,
                "git_revision": revision(),
                "models": {model: configs[model] for model in models},
                "configuration_source": (
                    "repository_tuning_grid"
                    if args.experiment in ("reduced", "full_tuning")
                    else str(args.hyperparameters_from.resolve())
                ),
                "configuration_selection": "maximum validation PR-AUC per model",
                "winner_selection": "maximum validation PR-AUC across models",
                "threshold_selection": "maximum F1 on validation per model",
                "test_role": "final metrics only; never used for selection",
                "seed": SEED,
            },
        )
        X_train_raw = arrays["X_train"]
        y_train = arrays["y_train"]
        scaler_path = args.output_dir / "standard_scaler.joblib"
        if scaler_path.exists():
            scaler = joblib.load(scaler_path)
        else:
            print(f"Fit StandardScaler su {len(X_train_raw):,} righe train-only", flush=True)
            scaler = StandardScaler().fit(X_train_raw)
            joblib.dump(scaler, scaler_path)
        X_train = scaled_memmap(X_train_raw, args.output_dir / "X_train_scaled.npy", scaler)
        X_validation = scaled_memmap(
            arrays["X_validation"], args.output_dir / "X_validation_scaled.npy", scaler
        )
        X_test = scaled_memmap(arrays["X_test"], args.output_dir / "X_test_scaled.npy", scaler)
        y_validation = arrays["y_validation"]
        y_test = arrays["y_test"]
        n_cells = int(protocol["grid"]["n_cells"])

        tuning_rows = []
        metric_rows = baseline_rows(arrays, protocol)
        chosen = {}
        thresholds = {}
        validation_scores_by_model = {}
        test_scores_by_model = {}

        for model_index, model_name in enumerate(models, start=1):
            print(
                f"[{model_index}/{len(models)}] {MODEL_LABELS[model_name]}: "
                f"{len(configs[model_name])} configurazioni",
                flush=True,
            )
            best = None
            for config_index, config in enumerate(configs[model_name], start=1):
                print(f"  config {config_index}: {config}", flush=True)
                fit_start = time.time()
                history = None
                best_epoch = None
                device = None
                if model_name in DEEP_MODELS:
                    fitted, validation_scores, best_epoch, history, device = train_torch_model(
                        model_name,
                        config,
                        X_train,
                        y_train,
                        X_validation,
                        y_validation,
                        LOOK_BACK,
                        len(FEATURE_NAMES),
                        args.max_epochs,
                        args.patience,
                        args.batch_size,
                        args.inference_batch_size,
                        args.num_workers,
                        SEED + config_index - 1,
                    )
                else:
                    fitted = create_model(model_name, config)
                    fitted.fit(X_train, y_train)
                    validation_scores = predict_sklearn_scores(fitted, X_validation)
                validation_pr_auc = float(
                    average_precision_score(y_validation, validation_scores)
                )
                elapsed = time.time() - fit_start
                tuning_rows.append(
                    {
                        "model": model_name,
                        "config_index": config_index,
                        "parameters": json.dumps(config, sort_keys=True),
                        "validation_pr_auc": validation_pr_auc,
                        "best_epoch": best_epoch,
                        "elapsed_seconds": elapsed,
                    }
                )
                if history is not None:
                    write_json(
                        args.output_dir / f"{model_name}_config_{config_index}_history.json",
                        history,
                    )
                print(
                    f"    validation PR-AUC={validation_pr_auc:.5f}, tempo={elapsed:.1f}s",
                    flush=True,
                )
                if best is None or validation_pr_auc > best["validation_pr_auc"]:
                    best = {
                        "model": fitted,
                        "parameters": config,
                        "validation_scores": validation_scores,
                        "validation_pr_auc": validation_pr_auc,
                        "best_epoch": best_epoch,
                        "device": device,
                    }
            assert best is not None
            threshold, validation_f1 = optimal_f1_threshold(
                y_validation, best["validation_scores"]
            )
            if model_name in DEEP_MODELS:
                test_scores = predict_torch_scores(
                    best["model"],
                    X_test,
                    LOOK_BACK,
                    len(FEATURE_NAMES),
                    best["device"],
                    args.inference_batch_size,
                    args.num_workers,
                )
                torch_artifact(
                    best["model"],
                    model_name,
                    best["parameters"],
                    args.output_dir / f"model_{model_name}.pt",
                )
            else:
                test_scores = predict_sklearn_scores(best["model"], X_test)
                joblib.dump(best["model"], args.output_dir / f"model_{model_name}.joblib")
            np.save(
                args.output_dir / f"scores_validation_{model_name}.npy",
                best["validation_scores"].astype(np.float32),
                allow_pickle=False,
            )
            np.save(
                args.output_dir / f"scores_test_{model_name}.npy",
                test_scores.astype(np.float32),
                allow_pickle=False,
            )
            chosen[model_name] = {
                "parameters": best["parameters"],
                "validation_pr_auc": best["validation_pr_auc"],
                "best_epoch": best["best_epoch"],
            }
            thresholds[model_name] = {
                "threshold": threshold,
                "selection": "maximum F1 on validation",
                "validation_f1": validation_f1,
            }
            validation_scores_by_model[model_name] = best["validation_scores"]
            test_scores_by_model[model_name] = test_scores
            for split, labels, scores in (
                ("validation", y_validation, best["validation_scores"]),
                ("test", y_test, test_scores),
            ):
                metric_rows.extend(
                    all_year_and_jja_rows(
                        model_name,
                        split,
                        labels,
                        scores,
                        arrays[f"dates_{split}"],
                        n_cells,
                        threshold,
                        arrays[f"climatology_{split}"],
                    )
                )
            write_json(args.output_dir / "selected_hyperparameters.json", {"models": chosen})
            write_json(args.output_dir / "selected_thresholds.json", {"models": thresholds})
            pd.DataFrame(tuning_rows).to_csv(
                args.output_dir / "validation_tuning.csv", index=False
            )
            write_metric_tables(metric_rows, models, args.output_dir, args.experiment)

        winner = max(models, key=lambda name: chosen[name]["validation_pr_auc"])
        write_json(
            args.output_dir / "winner.json",
            {
                "model": winner,
                "model_label": MODEL_LABELS[winner],
                "selection_metric": "validation_pr_auc",
                "validation_pr_auc": chosen[winner]["validation_pr_auc"],
                "official": args.experiment in FULL_EXPERIMENTS,
            },
        )
        save_reliability(y_test, test_scores_by_model[winner], args.output_dir)
        if args.bootstrap:
            print(f"Bootstrap a blocchi per anno del vincitore: {args.bootstrap} repliche", flush=True)
            confidence = bootstrap_winner(
                y_test,
                test_scores_by_model[winner],
                arrays["climatology_test"],
                arrays["dates_test"],
                n_cells,
                thresholds[winner]["threshold"],
                args.bootstrap,
            )
            write_json(args.output_dir / "winner_bootstrap_ci.json", confidence)

        metadata.update(
            {
                "status": "completed",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.time() - started,
                "experiment": args.experiment,
                "training_data_mode": data_mode,
                "models": list(models),
                "prepared_protocol": str(protocol_path.resolve()),
                "prepared_protocol_sha256": sha256_file(protocol_path),
                "winner": winner,
            }
        )
        write_json(metadata_path, metadata)
        print(f"Completato. Vincitore su validation: {MODEL_LABELS[winner]}", flush=True)
    except Exception as error:
        metadata.update(
            {
                "status": "failed",
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.time() - started,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
        )
        write_json(metadata_path, metadata)
        raise


if __name__ == "__main__":
    main()
