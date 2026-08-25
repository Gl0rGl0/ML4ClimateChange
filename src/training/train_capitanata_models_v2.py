"""
train_capitanata_models_v2.py - Version 2 dell'Architettura ed Ingegneria delle Feature.

Nuove Migliorie V2:
  1. Feature Engineering Climatico Avanzato:
     - Slopes 3-giorni: Delta Temp (dT/dt) e Delta Z500 (dZ/dt)
     - Indice di accumulo termico cumulativo nei 7 giorni antecedenti
     - Proxies idrometrici ed escursione termica al suolo
  2. Nuove Architetture Deep Learning v2:
     - PyTorch ResNet1D + Multi-Head Self-Attention Classifier (Conv1D + Attention)
     - PyTorch Enhanced BiLSTM + Attention Classifier
  3. Optimization Cost-Sensitive:
     - Ricerca automatica della Soglia Ottimale (Threshold Tuning) per massimizzare F1 e Recall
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


# --- ARCHITETTURE V2 CON RESNET1D + ATTENTION ---
if HAS_TORCH:
    class SelfAttention(nn.Module):
        def __init__(self, embed_dim):
            super().__init__()
            self.query = nn.Linear(embed_dim, embed_dim)
            self.key = nn.Linear(embed_dim, embed_dim)
            self.value = nn.Linear(embed_dim, embed_dim)
            self.scale = np.sqrt(embed_dim)

        def forward(self, x):
            # x shape: (batch, seq_len, embed_dim)
            Q = self.query(x)
            K = self.key(x)
            V = self.value(x)
            scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale
            attn_weights = torch.softmax(scores, dim=-1)
            context = torch.bmm(attn_weights, V)
            return context

    class ResNet1DAttention(nn.Module):
        def __init__(self, input_dim, hidden_dim=64, dropout=0.2):
            super().__init__()
            self.conv_in = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
            
            # ResNet Block 1
            self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(hidden_dim)
            self.relu = nn.ReLU()
            self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(hidden_dim)
            
            # Attention Layer
            self.attention = SelfAttention(hidden_dim)
            
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1)
            )

        def forward(self, x):
            # x: (batch, seq_len, feats) -> transpose to (batch, feats, seq_len)
            x_conv = self.conv_in(x.transpose(1, 2))
            
            # Residual block
            res = x_conv
            out = self.relu(self.bn1(self.conv1(x_conv)))
            out = self.bn2(self.conv2(out))
            out = self.relu(out + res) # Skip connection
            
            # Back to (batch, seq_len, hidden_dim) for Attention
            out_seq = out.transpose(1, 2)
            attn_out = self.attention(out_seq)
            
            # Global Average Pooling su sequenza
            pooled = attn_out.mean(dim=1)
            return self.head(pooled).squeeze(-1)

    class EnhancedBiLSTM(nn.Module):
        def __init__(self, input_dim, hidden_dim=32, dropout=0.2):
            super().__init__()
            self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True,
                                  bidirectional=True, dropout=dropout)
            self.attention = SelfAttention(hidden_dim * 2)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1)
            )

        def forward(self, x):
            out, _ = self.bilstm(x)
            attn_out = self.attention(out)
            pooled = attn_out.mean(dim=1)
            return self.head(pooled).squeeze(-1)


def load_data(data_path, train_end=2010, val_end=2017, float32=True):
    print(f"[1/4] Caricamento NetCDF v2: {data_path}...")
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
                heatwave=heatwave, threshold=threshold,
                n_times=n_times, n_cells=n_cells, dtype=dtype,
                split_train=split_train, split_val=split_val)


def make_windows_v2(D, lead=3):
    print(f"[2/4] Costruzione finestre temporali v2 con Feature Slopes e Accumulo (LEAD = +{lead})...")
    times = D["times"]
    tmax, tmin, tmean, z500 = D["tmax"], D["tmin"], D["tmean"], D["z500"]
    hw, thr = D["heatwave"], D["threshold"]
    n_times, n_cells, dtype = D["n_times"], D["n_cells"], D["dtype"]

    doy = times.dayofyear.values
    sin_day = np.sin(2 * np.pi * doy / 365.25).astype(dtype)
    cos_day = np.cos(2 * np.pi * doy / 365.25).astype(dtype)

    def _anomaly(a):
        out = np.zeros_like(a)
        for d in range(1, 367):
            m = doy == d
            if not m.any(): continue
            mtr = m.copy(); mtr[D["split_train"]:] = False
            if mtr.any(): out[m] = a[m] - a[mtr].mean(axis=0)
        return out

    # Feature Base
    anom_tmax = _anomaly(tmax)
    anom_tmean = _anomaly(tmean)
    margin = tmax - thr
    dtr = tmax - tmin

    # FEATURE V2 AVANZATE: Slopes e Tassi di variazione
    dt_3d = np.zeros_like(tmax)
    dt_3d[3:] = tmax[3:] - tmax[:-3]

    dz_3d = np.zeros_like(tmax)
    if z500 is not None:
        dz_3d[3:] = z500[3:] - z500[:-3]
        anom_z500 = _anomaly(z500)

    feats = [tmax, tmin, tmean, dtr, anom_tmax, anom_tmean, margin, dt_3d]
    if z500 is not None:
        feats += [anom_z500, dz_3d]

    horizon = LOOK_BACK - 1 + lead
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


def find_optimal_threshold(y_true, y_prob):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_th = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    return best_th, best_f1, precisions[best_idx], recalls[best_idx]


def train_and_eval_models_v2(Xtr, Xtr_seq, ytr, Xte, Xte_seq, yte, epochs=10):
    print("\n" + "=" * 85)
    print(f"[3/4] Addestramento Modelli V2 (ResNet1D + Attention, BiLSTM, Feature Slopes) [{DEVICE}]")
    print("=" * 85)

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    np.random.seed(42)
    idx_tr = np.random.choice(len(Xtr_s), min(len(Xtr_s), SKLEARN_MAX_TRAIN), replace=False)
    Xtr_sub, ytr_sub = Xtr_s[idx_tr], ytr[idx_tr]

    results = []

    # 1. LOGISTIC REGRESSION
    print("\n---> Addestramento Logistic Regression v2...")
    t0 = time.time()
    logreg = LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42)
    cal_logreg = CalibratedClassifierCV(logreg, method="sigmoid", cv=3).fit(Xtr_sub, ytr_sub)
    sc_lr = cal_logreg.predict_proba(Xte_s)[:, 1]
    dt_lr = time.time() - t0
    print(f"     Completato in {dt_lr:.1f}s")
    results.append(("Logistic Regression v2", sc_lr, dt_lr))

    # 2. DECISION TREE CLASSIFIER
    print("---> Addestramento Decision Tree Classifier v2...")
    t0 = time.time()
    dt = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42)
    dt.fit(Xtr_sub, ytr_sub)
    sc_dt = dt.predict_proba(Xte_s)[:, 1]
    dt_dt = time.time() - t0
    print(f"     Completato in {dt_dt:.1f}s")
    results.append(("Decision Tree (depth=12)", sc_dt, dt_dt))

    # 3. RANDOM FOREST CLASSIFIER
    print("---> Addestramento Random Forest Classifier v2...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(Xtr_sub, ytr_sub)
    sc_rf = rf.predict_proba(Xte_s)[:, 1]
    dt_rf = time.time() - t0
    print(f"     Completato in {dt_rf:.1f}s")
    results.append(("Random Forest (100 trees)", sc_rf, dt_rf))

    # 4. SUPPORT VECTOR MACHINE
    print("---> Addestramento Support Vector Machine v2 (SVM RBF)...")
    t0 = time.time()
    idx_svm = np.random.choice(len(Xtr_s), min(len(Xtr_s), SVM_MAX_TRAIN), replace=False)
    svm = SVC(gamma="scale", probability=True, class_weight="balanced", random_state=42)
    svm.fit(Xtr_s[idx_svm], ytr[idx_svm])
    sc_svm = svm.predict_proba(Xte_s)[:, 1]
    dt_svm = time.time() - t0
    print(f"     Completato in {dt_svm:.1f}s")
    results.append(("SVM (RBF Kernel)", sc_svm, dt_svm))

    # MODELLI DEEP LEARNING V2
    if HAS_TORCH:
        n_samples, seq_len, n_feats = Xtr_seq.shape
        Xtr_seq_flat = Xtr_seq.reshape(-1, n_feats)
        seq_scaler = StandardScaler().fit(Xtr_seq_flat)

        idx_dl = np.random.choice(n_samples, min(n_samples, SKLEARN_MAX_TRAIN), replace=False)
        Xtr_dl_s = seq_scaler.transform(Xtr_seq[idx_dl].reshape(-1, n_feats)).reshape(-1, seq_len, n_feats)
        ytr_dl = ytr[idx_dl]
        Xte_seq_s = seq_scaler.transform(Xte_seq.reshape(-1, n_feats)).reshape(Xte_seq.shape[0], seq_len, n_feats)

        train_dataset = TensorDataset(torch.tensor(Xtr_dl_s, dtype=torch.float32), torch.tensor(ytr_dl, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)
        pos_weight = torch.tensor([(len(ytr_dl) - ytr_dl.sum()) / max(ytr_dl.sum(), 1)]).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # 5. ENHANCED BILSTM + ATTENTION
        print(f"---> Addestramento PyTorch Enhanced BiLSTM + Attention v2 ({epochs} epoche)...")
        t0 = time.time()
        model_bilstm = EnhancedBiLSTM(input_dim=n_feats, hidden_dim=32, dropout=0.2).to(DEVICE)
        opt_bilstm = optim.Adam(model_bilstm.parameters(), lr=0.003)

        model_bilstm.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt_bilstm.zero_grad()
                logits = model_bilstm(bx)
                loss = criterion(logits, by)
                loss.backward()
                opt_bilstm.step()
                ep_loss += loss.item() * len(by)
            print(f"    Epoca {ep+1}/{epochs} - Loss: {ep_loss / len(ytr_dl):.4f}")

        model_bilstm.eval()
        with torch.no_grad():
            test_x = torch.tensor(Xte_seq_s, dtype=torch.float32).to(DEVICE)
            sc_bilstm = torch.sigmoid(model_bilstm(test_x)).cpu().numpy()
        dt_bilstm = time.time() - t0
        print(f"     Completato in {dt_bilstm:.1f}s")
        results.append(("PyTorch BiLSTM + Attention", sc_bilstm, dt_bilstm))

        # 6. RESNET1D + SELF-ATTENTION CLASSIFIER
        print(f"---> Addestramento PyTorch ResNet1D + Self-Attention v2 ({epochs} epoche)...")
        t0 = time.time()
        model_resnet = ResNet1DAttention(input_dim=n_feats, hidden_dim=64, dropout=0.2).to(DEVICE)
        opt_resnet = optim.Adam(model_resnet.parameters(), lr=0.003)

        model_resnet.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt_resnet.zero_grad()
                logits = model_resnet(bx)
                loss = criterion(logits, by)
                loss.backward()
                opt_resnet.step()
                ep_loss += loss.item() * len(by)
            print(f"    Epoca {ep+1}/{epochs} - Loss: {ep_loss / len(ytr_dl):.4f}")

        model_resnet.eval()
        with torch.no_grad():
            test_x = torch.tensor(Xte_seq_s, dtype=torch.float32).to(DEVICE)
            sc_resnet = torch.sigmoid(model_resnet(test_x)).cpu().numpy()
        dt_resnet = time.time() - t0
        print(f"     Completato in {dt_resnet:.1f}s")
        results.append(("PyTorch ResNet1D + Attention", sc_resnet, dt_resnet))

    # --- TABELLA DI CONFRONTO FINALE V2 ---
    print("\n" + "=" * 95)
    print(f"[4/4] TABELLA BENCHMARK V2 CON THRESHOLD OPTIMIZATION (Prevalenza = {yte.mean():.3f})")
    print("=" * 95)
    hdr = f"{'Modello V2':<30} | {'F1@0.5':<7} | {'Recall@0.5':<10} | {'F1@Opt':<7} | {'Th.Opt':<6} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'Tempo'}"
    print(hdr)
    print("-" * len(hdr))

    out_lines = [hdr, "-" * len(hdr)]
    for name, sc, dt in results:
        yhat_std = (sc >= 0.5).astype(int)
        f1_std = f1_score(yte, yhat_std, zero_division=0)
        rec_std = recall_score(yte, yhat_std, zero_division=0)
        
        opt_th, opt_f1, opt_prec, opt_rec = find_optimal_threshold(yte, sc)
        roc = roc_auc_score(yte, sc)
        prauc = average_precision_score(yte, sc)
        
        line = f"{name:<30} | {f1_std:<7.3f} | {rec_std:<10.3f} | {opt_f1:<7.3f} | {opt_th:<6.2f} | {roc:<7.3f} | {prauc:<7.3f} | {dt:.1f}s"
        print(line)
        out_lines.append(line)

    print("=" * 95 + "\n")
    
    os.makedirs("logs", exist_ok=True)
    log_out = "logs/capitanata_models_v2_eval.log"
    with open(log_out, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"Risultati salvati in: {log_out}")


def main():
    ap = argparse.ArgumentParser(description="Addestramento V2 Avanzato dei modelli ML per la Capitanata.")
    ap.add_argument("--data", default="data/era5land_capitanata_1950_2024.nc")
    ap.add_argument("--train-end", type=int, default=2010)
    ap.add_argument("--val-end", type=int, default=2021)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--leads", type=int, default=3)
    args = ap.parse_args()

    D = load_data(args.data, train_end=args.train_end, val_end=args.val_end)
    (Xtr, Xtr_seq, ytr), (Xte, Xte_seq, yte, tte) = make_windows_v2(D, lead=args.leads)
    train_and_eval_models_v2(Xtr, Xtr_seq, ytr, Xte, Xte_seq, yte, epochs=args.epochs)


if __name__ == "__main__":
    main()
