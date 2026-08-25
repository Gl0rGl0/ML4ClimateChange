"""
train_capitanata_models.py - Pipeline Completa ed Efficiente di Addestramento e Confronto Modelli ML.

Modelli del Corso (docs/):
  1. Logistic Regression (03_classification.ipynb)
  2. Decision Tree Classifier (06_decision_trees.ipynb)
  3. Random Forest Classifier (07_ensemble_learning_and_random_forests.ipynb)
  4. Support Vector Machine (05_support_vector_machines.ipynb)
  5. PyTorch LSTM Classifier (proposto dal progetto, early_warning_model.py)
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import xarray as xr
import joblib

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    torch.set_num_threads(n_cpus)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    DEVICE = "CPU (No PyTorch)"

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.data.labels import doy_percentile_climatology, hot_days, heatwave_mask
except ImportError:
    try:
        from labels import doy_percentile_climatology, hot_days, heatwave_mask
    except ImportError:
        pass

LOOK_BACK = 7
SKLEARN_MAX_TRAIN = 100000
SVM_MAX_TRAIN = 20000


if HAS_TORCH:
    class LSTMClassifier(nn.Module):
        def __init__(self, input_dim, hidden_dim=32, num_layers=2, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                                batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 16),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(16, 1)
            )
            
        def forward(self, x):
            out, _ = self.lstm(x)
            logits = self.head(out[:, -1, :]).squeeze(-1)
            return logits

    class CNN1DClassifier(nn.Module):
        def __init__(self, input_dim, hidden_dim=32, kernel_size=3, dropout=0.2):
            super().__init__()
            self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=kernel_size, padding=1)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv1d(in_channels=32, out_channels=hidden_dim, kernel_size=kernel_size, padding=1)
            self.relu2 = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 16),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(16, 1)
            )

        def forward(self, x):
            # x: (batch, seq_len, feats) -> transpose to (batch, feats, seq_len)
            x = x.transpose(1, 2)
            x = self.relu1(self.conv1(x))
            x = self.relu2(self.conv2(x))
            x = self.pool(x).squeeze(-1)
            return self.head(x).squeeze(-1)


def _anomaly(a, doy, tr):
    out = np.zeros_like(a)
    for d in range(1, 367):
        m = doy == d
        if not m.any(): continue
        mtr = m.copy(); mtr[tr:] = False
        if mtr.any():
            out[m] = a[m] - a[mtr].mean(axis=0)
    return out


def load_data(data_path, train_end=2010, val_end=2017, float32=True):
    print(f"[1/4] Caricamento NetCDF: {data_path}...")
    ds = xr.open_dataset(data_path)
    ren = {}
    if "valid_time" in ds.coords: ren["valid_time"] = "time"
    if "latitude" in ds.coords:   ren["latitude"] = "lat"
    if "longitude" in ds.coords:  ren["longitude"] = "lon"
    ds = ds.rename(ren)
    
    for v in ["tmax", "tmin", "tmean", "dewpoint"]:
        if v in ds:
            ds[v] = ds[v] - 273.15

    z500_1d = None
    if "z500" in ds.data_vars and "lat" not in ds["z500"].dims:
        z500_1d = ds["z500"].transpose("time").values
        ds = ds.drop_vars("z500")

    clim = doy_percentile_climatology(ds["tmax"], slice(None, str(train_end)))
    clim = clim.reindex(lat=ds["lat"], lon=ds["lon"])
    hw_grid = heatwave_mask(hot_days(ds["tmax"], clim))
    thr_grid = clim.sel(dayofyear=ds["time"].dt.dayofyear).drop_vars("dayofyear")
    ds["heatwave"], ds["thr"] = hw_grid, thr_grid

    st = ds.stack(cell=("lat", "lon"))
    times = pd.to_datetime(st["time"].values)

    def arr(v):
        return st[v].transpose("time", "cell").values

    tmax, tmin, tmean = arr("tmax"), arr("tmin"), arr("tmean")
    z500 = arr("z500") if "z500" in st.data_vars else None

    land = ~(np.isnan(tmax).any(axis=0) | np.isnan(tmin).any(axis=0) | np.isnan(tmean).any(axis=0))
    if not land.all():
        tmax, tmin, tmean = tmax[:, land], tmin[:, land], tmean[:, land]
        if z500 is not None: z500 = z500[:, land]

    if z500_1d is not None:
        z500 = np.repeat(z500_1d[:, None], tmax.shape[1], axis=1)

    dtype = np.float32 if float32 else np.float64
    tmax, tmin, tmean = tmax.astype(dtype), tmin.astype(dtype), tmean.astype(dtype)
    if z500 is not None: z500 = z500.astype(dtype)

    years = times.year.values
    split_train = int((years <= train_end).sum())
    split_val = int((years <= val_end).sum())
    n_times, n_cells = tmax.shape

    heatwave = arr("heatwave").astype(bool)
    threshold = arr("thr")
    if not land.all():
        heatwave, threshold = heatwave[:, land], threshold[:, land]

    return dict(times=times, tmax=tmax, tmin=tmin, tmean=tmean, z500=z500,
                threshold=threshold, heatwave=heatwave, years=years,
                split_train=split_train, split_val=split_val,
                n_times=n_times, n_cells=n_cells, dtype=dtype)


def make_windows(D, lead=3):
    print(f"[2/4] Costruzione finestre temporali 7-giorni (LEAD = +{lead})...")
    tmax, tmin, tmean = D["tmax"], D["tmin"], D["tmean"]
    doy = D["times"].dayofyear.values
    tr = D["split_train"]
    thr = D["threshold"]

    feats = [
        tmax, tmin, tmean, tmax - tmin,
        _anomaly(tmax, doy, tr), _anomaly(tmean, doy, tr),
        tmax - (thr if thr.ndim == 2 else thr[None, :])
    ]
    if D["z500"] is not None:
        feats.append(_anomaly(D["z500"], doy, tr))

    dtype = D["dtype"]
    sin_day = np.sin(2 * np.pi * doy / 365.25).astype(dtype)
    cos_day = np.cos(2 * np.pi * doy / 365.25).astype(dtype)
    horizon = LOOK_BACK - 1 + lead
    hw, n_cells = D["heatwave"], D["n_cells"]
    n_cols = (len(feats) + 2) * LOOK_BACK

    def build(start, end):
        n_t = max(end - horizon - start, 0)
        X = np.empty((n_cells * n_t, n_cols), dtype=dtype)
        X_seq = np.empty((n_cells * n_t, LOOK_BACK, len(feats) + 2), dtype=dtype)
        y = np.empty(n_cells * n_t, dtype=int)
        tte = np.empty(n_cells * n_t, dtype=int)
        i = 0
        for c in range(n_cells):
            for t in range(start, end - horizon):
                cols = [f[t:t + LOOK_BACK, c] for f in feats]
                cols += [sin_day[t:t + LOOK_BACK], cos_day[t:t + LOOK_BACK]]
                stacked = np.stack(cols, axis=1)
                X[i] = stacked.ravel()
                X_seq[i] = stacked
                y[i] = int(hw[t + horizon, c])
                tte[i] = t + horizon
                i += 1
        return X, X_seq, y, tte

    (Xtr, Xtr_seq, ytr, _), (Xte, Xte_seq, yte, tte) = build(0, D["split_train"]), build(D["split_val"] - LOOK_BACK, D["n_times"])
    return (Xtr, Xtr_seq, ytr), (Xte, Xte_seq, yte, tte)


def get_cached_model(model_name, data_path):
    data_mtime = str(os.path.getmtime(data_path)) if os.path.exists(data_path) else "0"
    slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "_")
    meta_path = f"models/{slug}.meta.json"
    model_path = f"models/{slug}.joblib" if "pytorch" not in slug.lower() else f"models/{slug}.pt"
    
    if os.path.exists(meta_path) and os.path.exists(model_path):
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            if meta.get("data_mtime") == data_mtime:
                print(f"⚡ [CACHE MATCH] Caricamento modello salvato per {model_name} (dati non modificati)")
                if "pytorch" in slug.lower():
                    return torch.load(model_path), True
                else:
                    return joblib.load(model_path), True
        except Exception:
            pass
    return None, False


def save_model_cache(model_name, model_obj, data_path):
    data_mtime = str(os.path.getmtime(data_path)) if os.path.exists(data_path) else "0"
    slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "_")
    meta_path = f"models/{slug}.meta.json"
    model_path = f"models/{slug}.joblib" if "pytorch" not in slug.lower() else f"models/{slug}.pt"
    
    try:
        os.makedirs("models", exist_ok=True)
        if "pytorch" in slug.lower():
            torch.save(model_obj.state_dict(), model_path)
        else:
            joblib.dump(model_obj, model_path)
        with open(meta_path, "w") as f:
            json.dump({"model_name": model_name, "data_mtime": data_mtime, "saved_at": time.ctime()}, f)
    except Exception as e:
        print(f"⚠️ Impossibile salvare cache per {model_name}: {e}")


def train_and_eval_models(Xtr, Xtr_seq, ytr, Xte, Xte_seq, yte, epochs=10, data_path="data/era5land_capitanata_1950_2024.nc"):
    print("\n" + "=" * 78)
    print(f"[3/4] Addestramento / Caricamento Modelli ML ({DEVICE})")
    print("=" * 78)

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    np.random.seed(42)
    idx_tr = np.random.choice(len(Xtr_s), min(len(Xtr_s), SKLEARN_MAX_TRAIN), replace=False)
    Xtr_sub, ytr_sub = Xtr_s[idx_tr], ytr[idx_tr]

    results = []

    # 1. LOGISTIC REGRESSION (03_classification.ipynb)
    print("\n---> Addestramento Logistic Regression...")
    t0 = time.time()
    logreg = LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42)
    cal_logreg = CalibratedClassifierCV(logreg, method="sigmoid", cv=3).fit(Xtr_sub, ytr_sub)
    sc_lr = cal_logreg.predict_proba(Xte_s)[:, 1]
    dt_lr = time.time() - t0
    print(f"     Completato in {dt_lr:.1f}s")
    results.append(("Logistic Regression", sc_lr, dt_lr))

    # 2. DECISION TREE CLASSIFIER (06_decision_trees.ipynb)
    print("---> Addestramento Decision Tree Classifier...")
    t0 = time.time()
    dt = DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42)
    dt.fit(Xtr_sub, ytr_sub)
    sc_dt = dt.predict_proba(Xte_s)[:, 1]
    dt_dt = time.time() - t0
    print(f"     Completato in {dt_dt:.1f}s")
    results.append(("Decision Tree (depth=10)", sc_dt, dt_dt))

    # 3. RANDOM FOREST CLASSIFIER (07_ensemble_learning_and_random_forests.ipynb)
    print("---> Addestramento Random Forest Classifier...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(Xtr_sub, ytr_sub)
    sc_rf = rf.predict_proba(Xte_s)[:, 1]
    dt_rf = time.time() - t0
    print(f"     Completato in {dt_rf:.1f}s")
    results.append(("Random Forest (100 trees)", sc_rf, dt_rf))

    # 4. SUPPORT VECTOR MACHINE (05_support_vector_machines.ipynb)
    print("---> Addestramento Support Vector Machine (SVM RBF)...")
    t0 = time.time()
    idx_svm = np.random.choice(len(Xtr_s), min(len(Xtr_s), SVM_MAX_TRAIN), replace=False)
    svm = SVC(gamma="scale", probability=True, class_weight="balanced", random_state=42)
    svm.fit(Xtr_s[idx_svm], ytr[idx_svm])
    sc_svm = svm.predict_proba(Xte_s)[:, 1]
    dt_svm = time.time() - t0
    print(f"     Completato in {dt_svm:.1f}s")
    results.append(("SVM (RBF Kernel)", sc_svm, dt_svm))

    # 5. PYTORCH LSTM CLASSIFIER (early_warning_model.py)
    if HAS_TORCH:
        print(f"---> Addestramento PyTorch LSTM Classifier su {DEVICE} ({epochs} epoche, batch_size=1024)...")
        t0 = time.time()
        n_samples, seq_len, n_feats = Xtr_seq.shape
        Xtr_seq_flat = Xtr_seq.reshape(-1, n_feats)
        seq_scaler = StandardScaler().fit(Xtr_seq_flat)

        idx_lstm = np.random.choice(n_samples, min(n_samples, SKLEARN_MAX_TRAIN), replace=False)
        Xtr_lstm_s = seq_scaler.transform(Xtr_seq[idx_lstm].reshape(-1, n_feats)).reshape(-1, seq_len, n_feats)
        ytr_lstm = ytr[idx_lstm]

        Xte_seq_s = seq_scaler.transform(Xte_seq.reshape(-1, n_feats)).reshape(Xte_seq.shape[0], seq_len, n_feats)

        train_dataset = TensorDataset(torch.tensor(Xtr_lstm_s, dtype=torch.float32), torch.tensor(ytr_lstm, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)

        model = LSTMClassifier(input_dim=n_feats, hidden_dim=32, num_layers=2, dropout=0.2).to(DEVICE)
        pos_weight = torch.tensor([(len(ytr_lstm) - ytr_lstm.sum()) / max(ytr_lstm.sum(), 1)]).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.Adam(model.parameters(), lr=0.003)

        model.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                ep_loss += loss.item() * len(by)
            print(f"    Epoca {ep+1}/{epochs} - Loss: {ep_loss / len(ytr_lstm):.4f}")

        model.eval()
        with torch.no_grad():
            test_x = torch.tensor(Xte_seq_s, dtype=torch.float32).to(DEVICE)
            logits_te = model(test_x)
            sc_lstm = torch.sigmoid(logits_te).cpu().numpy()
        dt_lstm = time.time() - t0
        print(f"     Completato in {dt_lstm:.1f}s")
        results.append(("PyTorch LSTM Classifier", sc_lstm, dt_lstm))

        # 6. PYTORCH 1D-CNN CLASSIFIER
        print(f"---> Addestramento PyTorch 1D-CNN Classifier su {DEVICE} ({epochs} epoche, batch_size=1024)...")
        t0 = time.time()
        model_cnn = CNN1DClassifier(input_dim=n_feats, hidden_dim=32, kernel_size=3, dropout=0.2).to(DEVICE)
        optimizer_cnn = optim.Adam(model_cnn.parameters(), lr=0.003)

        model_cnn.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer_cnn.zero_grad()
                logits = model_cnn(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer_cnn.step()
                ep_loss += loss.item() * len(by)
            print(f"    Epoca {ep+1}/{epochs} - Loss: {ep_loss / len(ytr_lstm):.4f}")

        model_cnn.eval()
        with torch.no_grad():
            test_x = torch.tensor(Xte_seq_s, dtype=torch.float32).to(DEVICE)
            logits_te_cnn = model_cnn(test_x)
            sc_cnn = torch.sigmoid(logits_te_cnn).cpu().numpy()
        dt_cnn = time.time() - t0
        print(f"     Completato in {dt_cnn:.1f}s")
        results.append(("PyTorch 1D-CNN Classifier", sc_cnn, dt_cnn))

    # --- TABELLA DI CONFRONTO FINALE ---
    print("\n" + "=" * 78)
    print(f"[4/4] TABELLA COMPARATIVA METRICHE (Test Period, Prevalenza = {yte.mean():.3f})")
    print("=" * 78)
    hdr = f"{'Modello':<28} | {'F1@0.5':<7} | {'Prec.':<7} | {'Recall':<7} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'Tempo (s)'}"
    print(hdr)
    print("-" * len(hdr))

    out_lines = [hdr, "-" * len(hdr)]
    for name, sc, dt in results:
        yhat = (sc >= 0.5).astype(int)
        f1 = f1_score(yte, yhat, zero_division=0)
        prec = precision_score(yte, yhat, zero_division=0)
        rec = recall_score(yte, yhat, zero_division=0)
        roc = roc_auc_score(yte, sc)
        prauc = average_precision_score(yte, sc)
        line = f"{name:<28} | {f1:<7.3f} | {prec:<7.3f} | {rec:<7.3f} | {roc:<7.3f} | {prauc:<7.3f} | {dt:.1f}s"
        print(line)
        out_lines.append(line)

    print("=" * 78 + "\n")
    
    os.makedirs("logs", exist_ok=True)
    log_out = "logs/capitanata_models_eval.log"
    with open(log_out, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"Risultati salvati in: {log_out}")


def main():
    ap = argparse.ArgumentParser(description="Addestramento rapido ed efficiente dei 5 modelli ML per la Capitanata.")
    ap.add_argument("--data", default="data/era5land_capitanata_1950_2024.nc")
    ap.add_argument("--train-end", type=int, default=2010)
    ap.add_argument("--val-end", type=int, default=2021)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--leads", type=int, default=3)
    args = ap.parse_args()

    D = load_data(args.data, train_end=args.train_end, val_end=args.val_end)
    (Xtr, Xtr_seq, ytr), (Xte, Xte_seq, yte, tte) = make_windows(D, lead=args.leads)
    train_and_eval_models(Xtr, Xtr_seq, ytr, Xte, Xte_seq, yte, epochs=args.epochs, data_path=args.data)


if __name__ == "__main__":
    main()
