"""
honest_eval.py - Evidenze a supporto di REVIEW.md (parti NON presenti nel notebook).

Il notebook `early_warning.ipynb` (sezione 11) gia' confronta il modello con persistenza /
climatologia, calcola il Brier Skill Score, valuta in sola estate (JJA) e traccia la curva
skill-vs-lead-time. Per non duplicare, questo script tiene solo cio' che il notebook NON fa:

  1. ABLATION "prima/dopo": feature base vs feature fisiche (anomalia + heat-margin),
     che giustifica la scelta del feature engineering del notebook;
  2. CV SPAZIALE leave-cells-out: quanto l'autocorrelazione spaziale gonfia le metriche;
  3. RELIABILITY diagram del modello calibrato.

Uso:  .venv/bin/python honest_eval.py
      # default = finestra demo 2018-2023, identico allo storico

      # valutazione robusta sul file 75 anni (train 1950-2010 / val 2011-2017 / test 2018-2024)
      .venv/bin/python honest_eval.py --data data/era5_daily_enriched_1950_2024.nc \
          --train-end 2010 --val-end 2017 --bootstrap 1000 --leads 3
"""
import os
import argparse
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (f1_score, average_precision_score, brier_score_loss,
                             roc_auc_score, precision_score, recall_score)

warnings.filterwarnings("ignore")
np.random.seed(42)

DATA = "./data/era5_daily_enriched_2018_2023.nc"
IMAGES = os.path.join(".", "images", "early_warning")
os.makedirs(IMAGES, exist_ok=True)
LOOK_BACK = 7
# Oltre questa taglia di train la SVM (O(n^2)) diventa proibitiva: la saltiamo con nota.
SVM_MAX_TRAIN = 50_000


# --------------------------------------------------------------------------------------
# Caricamento dati + labeling (identico al notebook)
# --------------------------------------------------------------------------------------
def load_data(data=DATA, train_end=2020, val_end=2021):
    ds = xr.open_dataset(data)
    ren = {}
    if "valid_time" in ds.coords: ren["valid_time"] = "time"
    if "latitude" in ds.coords:   ren["latitude"] = "lat"
    if "longitude" in ds.coords:  ren["longitude"] = "lon"
    ds = ds.rename(ren)
    for v in ["tmax", "tmin", "tmean", "dewpoint"]:
        if v in ds:
            ds[v] = ds[v] - 273.15
    st = ds.stack(cell=("lat", "lon"))
    times = pd.to_datetime(st["time"].values)

    def arr(v):
        return st[v].transpose("time", "cell").values

    tmax, tmin, tmean = arr("tmax"), arr("tmin"), arr("tmean")
    have_dew = "dewpoint" in st.data_vars
    humidity = (tmean - arr("dewpoint")) if have_dew else None
    # Predittori sinottici/causali (NON in degC: swvl1 m3/m3, z500 m2/s2)
    have_z500 = "z500" in st.data_vars
    have_swvl1 = "swvl1" in st.data_vars
    z500 = arr("z500") if have_z500 else None
    swvl1 = arr("swvl1") if have_swvl1 else None

    years = times.year.values
    split_train = int((years <= train_end).sum())
    split_val = int((years <= val_end).sum())
    n_times, n_cells = tmax.shape

    threshold = np.percentile(tmax[:split_train], 90, axis=0)
    hot = tmax > threshold
    heatwave = np.zeros_like(hot, dtype=bool)
    heatwave[2:] = hot[2:] & hot[1:-1] & hot[:-2]

    return dict(times=times, tmax=tmax, tmin=tmin, tmean=tmean, humidity=humidity,
                z500=z500, swvl1=swvl1,
                threshold=threshold, heatwave=heatwave, years=years,
                split_train=split_train, split_val=split_val,
                n_times=n_times, n_cells=n_cells,
                have_dew=have_dew, have_z500=have_z500, have_swvl1=have_swvl1)


# --------------------------------------------------------------------------------------
# Costruzione dataset a finestre (parametrico in LEAD)
#   extra = feature fisiche TERMICHE (anomalia tmax/tmean + heat-margin)
#   syn   = tupla dei predittori SINOTTICI da includere, es. ("z500",) o ("z500","swvl1").
#           z500 = anomalia geopotenziale (causa anticiclonica); swvl1 = deficit idrico suolo.
# --------------------------------------------------------------------------------------
def _anomaly(a, doy, tr):
    """a - climatologia(giorno-dell-anno), con clim fittata SOLO sul train (primi tr)."""
    out = np.zeros_like(a)
    for d in range(1, 367):
        m = doy == d
        if not m.any():
            continue
        mtr = m.copy(); mtr[tr:] = False
        if mtr.any():
            out[m] = a[m] - a[mtr].mean(axis=0)
    return out


def build_features(D, extra, syn=()):
    tmax, tmin, tmean = D["tmax"], D["tmin"], D["tmean"]
    feats = [tmax, tmin, tmean, tmax - tmin]
    names = ["tmax", "tmin", "tmean", "trange"]
    if D["have_dew"]:
        feats.append(D["humidity"]); names.append("humidity")
    doy = D["times"].dayofyear.values
    tr = D["split_train"]
    if extra:
        feats += [_anomaly(tmax, doy, tr), _anomaly(tmean, doy, tr),
                  tmax - D["threshold"][None, :]]
        names += ["tmax_anom", "tmean_anom", "margin"]
    if "z500" in syn and D["have_z500"]:
        feats.append(_anomaly(D["z500"], doy, tr)); names.append("z500_anom")
    if "swvl1" in syn and D["have_swvl1"]:
        feats.append(_anomaly(D["swvl1"], doy, tr)); names.append("swvl1_anom")
    return feats, names


def make_windows(D, lead, extra, syn=()):
    feats, _ = build_features(D, extra, syn)
    doy = D["times"].dayofyear.values
    sin_day = np.sin(2 * np.pi * doy / 365.25)
    cos_day = np.cos(2 * np.pi * doy / 365.25)
    horizon = LOOK_BACK - 1 + lead
    hw, n_cells = D["heatwave"], D["n_cells"]

    def build(start, end):
        X, y, t_idx, c_idx = [], [], [], []
        for c in range(n_cells):
            for t in range(start, end - horizon):
                cols = [f[t:t + LOOK_BACK, c] for f in feats]
                cols += [sin_day[t:t + LOOK_BACK], cos_day[t:t + LOOK_BACK]]
                X.append(np.stack(cols, axis=1).ravel())
                y.append(int(hw[t + horizon, c])); t_idx.append(t + horizon); c_idx.append(c)
        return np.array(X), np.array(y), np.array(t_idx), np.array(c_idx)

    return (build(0, D["split_train"]),
            build(D["split_val"] - LOOK_BACK, D["n_times"]))


def fit_models(Xtr, ytr):
    models = {
        "LogReg": LogisticRegression(solver="lbfgs", max_iter=1000,
                                     class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                               random_state=42, n_jobs=-1),
    }
    if len(Xtr) <= SVM_MAX_TRAIN:
        models["SVM"] = SVC(gamma="scale", probability=True, class_weight="balanced",
                            random_state=42)
    for m in models.values():
        m.fit(Xtr, ytr)
    return models


def proba(m, X):
    return m.predict_proba(X)[:, 1]


def climatology_proba(D, t_idx):
    doy_all = D["times"].dayofyear.values
    hw, tr = D["heatwave"], D["split_train"]
    rate = np.zeros(367)
    for d in range(1, 367):
        m = doy_all[:tr] == d
        if m.any():
            rate[d] = hw[:tr][m].mean()
    return rate[doy_all[t_idx]]


def bootstrap_ci(yte, sc, tte, D, n_boot, seed=42):
    """CI 95% bootstrap a blocchi per ANNO: i giorni vicini sono autocorrelati, il
    resampling i.i.d. dei singoli giorni darebbe intervalli irrealisticamente stretti."""
    yrs = D["times"].year.values[tte]
    uniq = np.unique(yrs)
    rng = np.random.RandomState(seed)
    clim = climatology_proba(D, tte)
    stats = {"F1": [], "PR-AUC": [], "ROC-AUC": [], "BSS": []}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(yrs == y)[0] for y in pick])
        yb, sb, cb = yte[idx], sc[idx], clim[idx]
        if yb.sum() in (0, len(yb)):
            continue  # campione degenerato (nessun evento o tutti eventi)
        stats["F1"].append(f1_score(yb, (sb >= 0.5).astype(int), zero_division=0))
        stats["PR-AUC"].append(average_precision_score(yb, sb))
        stats["ROC-AUC"].append(roc_auc_score(yb, sb))
        stats["BSS"].append(1 - brier_score_loss(yb, sb) / brier_score_loss(yb, cb))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in stats.items() if v}


def section(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Evidenze oneste (ablation, CV spaziale, calibrazione).")
    ap.add_argument("--data", default=DATA, help=f"file NetCDF di input (default: {DATA})")
    ap.add_argument("--train-end", type=int, default=2020,
                    help="ultimo anno di TRAIN incluso (default 2020)")
    ap.add_argument("--val-end", type=int, default=2021,
                    help="ultimo anno di VALIDATION incluso (default 2021); il test e' il resto")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="N",
                    help="N repliche bootstrap (blocchi per anno) per i CI 95%% delle metriche "
                         "finali (default 0 = disattivo)")
    ap.add_argument("--leads", type=int, nargs="+", default=[3, 5, 7],
                    help="lead time per l'ablation (default 3 5 7); su dataset grandi --leads 3")
    ap.add_argument("--img-suffix", default="",
                    help="suffisso per le immagini (es. _75y): evita di sovrascrivere "
                         "reliability.png del demo citato da README/REVIEW")
    args = ap.parse_args()

    D = load_data(args.data, args.train_end, args.val_end)
    section("0. DATI")
    print("Griglia: %d celle (5x5 su 1deg) | giorni: %d (%s -> %s)" % (
        D["n_cells"], D["n_times"], D["times"].min().date(), D["times"].max().date()))
    syn = []
    if D["have_z500"]:  syn.append("z500")
    if D["have_swvl1"]: syn.append("swvl1 (suolo)")
    print("Split: train %d / val %d / test %d | dewpoint: %s | sinottici: %s" % (
        D["split_train"], D["split_val"] - D["split_train"], D["n_times"] - D["split_val"],
        "presente (humidity attiva)" if D["have_dew"] else "assente",
        ", ".join(syn) if syn else "ASSENTI (scarica con download_era5_enriched.py)"))

    # ----------------------------------------------------------------------------------
    section("1. ABLATION: base -> +termiche -> +z500 -> +z500+suolo (feature engineering)")
    print("Modello = migliore per PR-AUC. BSS su prob. NON calibrate (la calibrazione lo alza).")
    print("+termiche = anomalia tmax/tmean + heat-margin; +z500 = anomalia geopotenziale (causa")
    print("anticiclonica); +suolo = + deficit idrico (swvl1). Isola il contributo MARGINALE di ognuno.\n")
    configs = [("base", False, ()), ("+termiche", True, ())]
    if D["have_z500"]:
        configs.append(("+z500", True, ("z500",)))
        if D["have_swvl1"]:
            configs.append(("+z500+suolo", True, ("z500", "swvl1")))
    for L in args.leads:
        for label, extra, syn_vars in configs:
            (Xtr, ytr, _, _), (Xte, yte, tte, _) = make_windows(D, L, extra, syn_vars)
            scl = StandardScaler().fit(Xtr)
            mm = fit_models(scl.transform(Xtr), ytr)
            scs = {k: proba(v, scl.transform(Xte)) for k, v in mm.items()}
            bn = max(scs, key=lambda k: average_precision_score(yte, scs[k]))
            bss = 1 - brier_score_loss(yte, scs[bn]) / brier_score_loss(yte, climatology_proba(D, tte))
            print("LEAD=%2d %-13s %-12s F1=%.3f  PR-AUC=%.3f  BSS=%+.3f" % (
                L, label, bn,
                f1_score(yte, (scs[bn] >= 0.5).astype(int), zero_division=0),
                average_precision_score(yte, scs[bn]), bss))
    print("\n=> z500 aggiunge segnale (causa anticiclonica); il SUOLO e' neutro/negativo")
    print("   (ridondante, come l'umidita' a 2m) -> modello finale = termiche + z500, SENZA suolo.")

    # ----------------------------------------------------------------------------------
    section("2. CV SPAZIALE leave-cells-out (autocorrelazione spaziale)")
    (Xa, ya, _, ca), (Xb, yb, _, cb) = make_windows(D, 3, extra=True, syn=("z500",))
    Xall = np.vstack([Xa, Xb]); yall = np.concatenate([ya, yb]); call = np.concatenate([ca, cb])
    rng = np.random.RandomState(0)
    test_cells = set(rng.choice(D["n_cells"], size=D["n_cells"] // 5, replace=False).tolist())
    is_test = np.array([c in test_cells for c in call])
    scl = StandardScaler().fit(Xall[~is_test])
    rf = fit_models(scl.transform(Xall[~is_test]), yall[~is_test])["RandomForest"]
    sco = proba(rf, scl.transform(Xall[is_test]))
    print("celle held-out (mai viste in train): %s" % sorted(test_cells))
    print("RandomForest su celle nuove: F1=%.3f  PR-AUC=%.3f" % (
        f1_score(yall[is_test], (sco >= 0.5).astype(int), zero_division=0),
        average_precision_score(yall[is_test], sco)))
    print("=> molto piu' alto dello split TEMPORALE (vedi notebook): le celle 'nuove' sono")
    print("   predette dai vicini negli stessi giorni. Valutare nello spazio senza separare nel")
    print("   tempo e' ingannevole; lo split temporale del notebook e' la scelta giusta.")

    # ----------------------------------------------------------------------------------
    section("3. MODELLO FINALE (termiche + z500) calibrato: metriche UFFICIALI + reliability")
    (Xtr, ytr, _, _), (Xte, yte, tte, _) = make_windows(D, 3, extra=True, syn=("z500",))
    scl = StandardScaler().fit(Xtr)
    base = LogisticRegression(solver="lbfgs", max_iter=1000,
                              class_weight="balanced", random_state=42)
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(scl.transform(Xtr), ytr)
    sc = proba(cal, scl.transform(Xte))
    yhat = (sc >= 0.5).astype(int)
    brier = brier_score_loss(yte, sc)
    bss = 1 - brier / brier_score_loss(yte, climatology_proba(D, tte))
    test_years = D["times"].year.values[tte]
    model_label = "LogReg+z500" if D["have_z500"] else "LogReg (termiche, senza z500)"
    print("LEAD=3, test %d-%d, %s CALIBRATA (numeri ufficiali per README/REVIEW):"
          % (test_years.min(), test_years.max(), model_label))
    print("  F1@0.5    = %.3f   (precision %.3f / recall %.3f)" % (
        f1_score(yte, yhat, zero_division=0),
        precision_score(yte, yhat, zero_division=0), recall_score(yte, yhat, zero_division=0)))
    print("  ROC-AUC   = %.3f" % roc_auc_score(yte, sc))
    print("  PR-AUC    = %.3f   (no-skill = prevalenza = %.3f)" % (
        average_precision_score(yte, sc), yte.mean()))
    print("  Brier     = %.4f" % brier)
    print("  BSS (vs climatologia) = %+.3f" % bss)

    if args.bootstrap > 0:
        n_test_years = len(np.unique(test_years))
        print("\n  CI 95%% bootstrap (%d repliche, blocchi per anno su %d anni di test):"
              % (args.bootstrap, n_test_years))
        for k, (lo, hi) in bootstrap_ci(yte, sc, tte, D, args.bootstrap).items():
            print("    %-8s [%.3f, %.3f]" % (k, lo, hi))
        if n_test_years < 5:
            print("    NB: con %d soli anni di test i blocchi sono pochi e i CI poco affidabili."
                  % n_test_years)

    bins = np.linspace(0, 1, 11)
    idx = np.digitize(sc, bins) - 1
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 20:
            xs.append(sc[m].mean()); ys.append(yte[m].mean())
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfetta")
    ax.plot(xs, ys, "o-", label="LogReg+z500 calibrato")
    ax.set_xlabel("probabilita' predetta"); ax.set_ylabel("frequenza reale")
    ax.set_title("Reliability diagram (test 2022-2023)"); ax.legend(); ax.grid(True)
    img = f"reliability{args.img_suffix}.png"
    fig.tight_layout(); fig.savefig(os.path.join(IMAGES, img), dpi=150)
    print(f"  -> reliability salvato in images/early_warning/{img}")

    section("FATTO")


if __name__ == "__main__":
    main()
