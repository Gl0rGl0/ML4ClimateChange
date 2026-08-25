"""Baseline euristici sulla Capitanata: persistenza, climatologia, majority.

Colma il buco della valutazione: sul sito reale il modello non era mai stato
confrontato con le regole banali (finora esistevano solo per la demo sul Po).

I baseline non richiedono di addestrare nulla: si calcolano dalle sole etichette.
La costruzione dei campioni replica esattamente quella di honest_eval.py
(LOOK_BACK=7, target a t+LOOK_BACK-1+lead) perche' i numeri siano confrontabili
con le metriche del modello gia' pubblicate.

Uso:
    python baselines_capitanata.py --data data/era5land_capitanata_1950_2024.nc \
        --train-end 2010 --val-end 2017 --leads 1 3 5 7 10
"""
import sys
import json
import argparse
import subprocess
import numpy as np
import xarray as xr
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, brier_score_loss)

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.data.labels import doy_percentile_climatology, hot_days, heatwave_mask
except ModuleNotFoundError:
    from labels import doy_percentile_climatology, hot_days, heatwave_mask

LOOK_BACK = 7


def carica(path, train_end, val_end, label):
    ds = xr.open_dataset(path)
    ren = {}
    if "valid_time" in ds.coords: ren["valid_time"] = "time"
    if "latitude" in ds.coords:   ren["latitude"] = "lat"
    if "longitude" in ds.coords:  ren["longitude"] = "lon"
    ds = ds.rename(ren)

    tmax = ds["tmax"]
    times = tmax.indexes["time"]
    years = times.year.values
    split_train = int((years <= train_end).sum())
    split_val = int((years <= val_end).sum())

    if label == "pa":
        # Perkins & Alexander: P90 per giorno-dell'anno, climatologia solo sul train
        clim = doy_percentile_climatology(tmax, slice(None, str(train_end)))
        hw = heatwave_mask(hot_days(tmax, clim)).values
        hw = hw.reshape(hw.shape[0], -1)
        t2 = tmax.values.reshape(tmax.shape[0], -1)
    else:
        # P90 piatto: una soglia per cella, stessa formula di honest_eval.py
        t2 = tmax.values.reshape(tmax.shape[0], -1)
        thr = np.percentile(t2[:split_train], 90, axis=0)
        hot = t2 > thr
        hw = np.zeros_like(hot, dtype=bool)
        hw[2:] = hot[2:] & hot[1:-1] & hot[:-2]

    # celle di terra: ERA5-Land mette NaN sul mare
    land = ~np.isnan(t2).any(axis=0)
    hw = hw[:, land]
    return dict(times=times, hw=hw, split_train=split_train, split_val=split_val,
                n_times=hw.shape[0], n_cells=hw.shape[1])


def campioni_test(D, lead):
    """Indici temporali dei target del test set, come li costruisce honest_eval."""
    horizon = LOOK_BACK - 1 + lead
    t0 = D["split_val"] - LOOK_BACK
    return np.arange(t0 + horizon, D["n_times"])


def climatologia(D, T):
    """Base-rate per giorno-dell'anno, stimato SOLO sul train."""
    doy = D["times"].dayofyear.values
    tr = D["split_train"]
    rate = np.zeros(367)
    for d in range(1, 367):
        m = doy[:tr] == d
        if m.any():
            rate[d] = D["hw"][:tr][m].mean()
    return np.repeat(rate[doy[T]][:, None], D["n_cells"], axis=1).ravel()


def metriche(y, s, clim):
    pred = (s >= 0.5).astype(int)
    br_m, br_c = brier_score_loss(y, s), brier_score_loss(y, clim)
    return dict(F1=f1_score(y, pred, zero_division=0),
                Prec=precision_score(y, pred, zero_division=0),
                Rec=recall_score(y, pred, zero_division=0),
                ROC=roc_auc_score(y, s) if len(np.unique(s)) > 1 else 0.5,
                PR=average_precision_score(y, s),
                Brier=br_m,
                BSS=1 - br_m / br_c if br_c > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5land_capitanata_1950_2024.nc")
    ap.add_argument("--train-end", type=int, default=2010)
    ap.add_argument("--val-end", type=int, default=2017)
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5, 7, 10])
    a = ap.parse_args()

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    print("=" * 78)
    print("BASELINE EURISTICI - CAPITANATA")
    print("=" * 78)
    print("comando   : " + " ".join(sys.argv))
    print("commit    : " + commit)
    print("dati      : " + a.data)
    print()

    for label in ("pa", "flat"):
        D = carica(a.data, a.train_end, a.val_end, label)
        nome = ("Perkins & Alexander (P90 per giorno-dell'anno)" if label == "pa"
                else "P90 piatto (una soglia per cella)")
        print("-" * 78)
        print(f"LABEL: {nome}")
        print(f"griglia {D['n_cells']} celle | train fino a {a.train_end} | "
              f"test da {a.val_end + 1}")
        print("-" * 78)

        for lead in a.leads:
            T = campioni_test(D, lead)
            y = D["hw"][T].ravel()
            pers = D["hw"][T - lead].ravel().astype(float)   # "canicola fra LEAD gg se c'e' oggi"
            clim = climatologia(D, T)
            majo = np.zeros_like(y, dtype=float)

            print(f"\nLEAD +{lead} | target dal {D['times'][T[0]].date()} "
                  f"al {D['times'][T[-1]].date()} | {len(y):,} campioni giorno-cella "
                  f"| prevalenza {y.mean():.4f}")
            print(f"  {'baseline':<14} {'F1':>7} {'Prec':>7} {'Rec':>7} "
                  f"{'ROC-AUC':>8} {'PR-AUC':>7} {'Brier':>7} {'BSS':>7}")
            for etichetta, s in (("persistenza", pers), ("climatologia", clim),
                                 ("majority", majo)):
                m = metriche(y, s, clim)
                print(f"  {etichetta:<14} {m['F1']:7.3f} {m['Prec']:7.3f} {m['Rec']:7.3f} "
                      f"{m['ROC']:8.3f} {m['PR']:7.3f} {m['Brier']:7.4f} {m['BSS']:7.3f}")
        print()


if __name__ == "__main__":
    main()
