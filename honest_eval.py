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
"""
import os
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
from sklearn.metrics import f1_score, average_precision_score, brier_score_loss

warnings.filterwarnings("ignore")
np.random.seed(42)

DATA = "./data/era5_daily_enriched_2018_2023.nc"
IMAGES = os.path.join(".", "images", "early_warning")
os.makedirs(IMAGES, exist_ok=True)
LOOK_BACK = 7


# --------------------------------------------------------------------------------------
# Caricamento dati + labeling (identico al notebook)
# --------------------------------------------------------------------------------------
def load_data():
    ds = xr.open_dataset(DATA)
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

    years = times.year.values
    split_train = int((years <= 2020).sum())
    split_val = int((years <= 2021).sum())
    n_times, n_cells = tmax.shape

    threshold = np.percentile(tmax[:split_train], 90, axis=0)
    hot = tmax > threshold
    heatwave = np.zeros_like(hot, dtype=bool)
    heatwave[2:] = hot[2:] & hot[1:-1] & hot[:-2]

    return dict(times=times, tmax=tmax, tmin=tmin, tmean=tmean, humidity=humidity,
                threshold=threshold, heatwave=heatwave, years=years,
                split_train=split_train, split_val=split_val,
                n_times=n_times, n_cells=n_cells, have_dew=have_dew)


# --------------------------------------------------------------------------------------
# Costruzione dataset a finestre (parametrico in LEAD; extra=feature fisiche)
# --------------------------------------------------------------------------------------
def build_features(D, extra):
    tmax, tmin, tmean = D["tmax"], D["tmin"], D["tmean"]
    feats = [tmax, tmin, tmean, tmax - tmin]
    names = ["tmax", "tmin", "tmean", "trange"]
    if D["have_dew"]:
        feats.append(D["humidity"]); names.append("humidity")
    if extra:
        doy = D["times"].dayofyear.values
        tr = D["split_train"]

        def clim_of(a):
            c = np.zeros_like(a)
            for d in range(1, 367):
                m = doy == d
                mtr = m.copy(); mtr[tr:] = False
                if mtr.any():
                    c[m] = a[mtr].mean(axis=0)
            return c

        feats += [tmax - clim_of(tmax), tmean - clim_of(tmean), tmax - D["threshold"][None, :]]
        names += ["tmax_anom", "tmean_anom", "margin"]
    return feats, names


def make_windows(D, lead, extra):
    feats, _ = build_features(D, extra)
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
        "SVM": SVC(gamma="scale", probability=True, class_weight="balanced", random_state=42),
    }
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


def section(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


# --------------------------------------------------------------------------------------
def main():
    D = load_data()
    section("0. DATI")
    print("Griglia: %d celle (5x5 su 1deg) | giorni: %d (%s -> %s)" % (
        D["n_cells"], D["n_times"], D["times"].min().date(), D["times"].max().date()))
    print("Split: train %d / val %d / test %d | dewpoint: %s" % (
        D["split_train"], D["split_val"] - D["split_train"], D["n_times"] - D["split_val"],
        "presente (humidity attiva)" if D["have_dew"] else "assente"))

    # ----------------------------------------------------------------------------------
    section("1. ABLATION: feature base vs feature fisiche (giustifica il feature engineering)")
    print("Modello = migliore per PR-AUC. BSS su prob. NON calibrate (nel notebook la")
    print("calibrazione porta il BSS a ~+0.36). 'ricche' = + anomalia tmax/tmean + heat-margin.\n")
    for L in [3, 5, 7]:
        for extra in (False, True):
            (Xtr, ytr, _, _), (Xte, yte, tte, _) = make_windows(D, L, extra)
            scl = StandardScaler().fit(Xtr)
            mm = fit_models(scl.transform(Xtr), ytr)
            scs = {k: proba(v, scl.transform(Xte)) for k, v in mm.items()}
            bn = max(scs, key=lambda k: average_precision_score(yte, scs[k]))
            bss = 1 - brier_score_loss(yte, scs[bn]) / brier_score_loss(yte, climatology_proba(D, tte))
            print("LEAD=%2d %-7s %-12s F1=%.3f  PR-AUC=%.3f  BSS=%+.3f" % (
                L, "ricche" if extra else "base", bn,
                f1_score(yte, (scs[bn] >= 0.5).astype(int), zero_division=0),
                average_precision_score(yte, scs[bn]), bss))

    # ----------------------------------------------------------------------------------
    section("2. CV SPAZIALE leave-cells-out (autocorrelazione spaziale)")
    (Xa, ya, _, ca), (Xb, yb, _, cb) = make_windows(D, 3, extra=True)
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
    section("3. RELIABILITY diagram (calibrazione del modello operativo)")
    (Xtr, ytr, _, _), (Xte, yte, _, _) = make_windows(D, 3, extra=True)
    scl = StandardScaler().fit(Xtr)
    base = LogisticRegression(solver="lbfgs", max_iter=1000,
                              class_weight="balanced", random_state=42)
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(scl.transform(Xtr), ytr)
    sc = proba(cal, scl.transform(Xte))
    bins = np.linspace(0, 1, 11)
    idx = np.digitize(sc, bins) - 1
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 20:
            xs.append(sc[m].mean()); ys.append(yte[m].mean())
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfetta")
    ax.plot(xs, ys, "o-", label="LogReg calibrato")
    ax.set_xlabel("probabilita' predetta"); ax.set_ylabel("frequenza reale")
    ax.set_title("Reliability diagram (test 2022-2023)"); ax.legend(); ax.grid(True)
    fig.tight_layout(); fig.savefig(os.path.join(IMAGES, "reliability.png"), dpi=150)
    print("Brier score (calibrato): %.4f -> salvato images/early_warning/reliability.png"
          % brier_score_loss(yte, sc))

    section("FATTO")


if __name__ == "__main__":
    main()
