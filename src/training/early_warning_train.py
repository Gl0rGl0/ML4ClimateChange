import os
import sys
import gc
import copy
import pickle
import argparse
import numpy as np
import pandas as pd
import xarray as xr

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, fbeta_score, precision_recall_curve,
                             roc_curve, roc_auc_score, average_precision_score)

import torch
import torch.nn as nn
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.models.early_warning_model import LSTMClassifier
except ModuleNotFoundError:
    from early_warning_model import LSTMClassifier

# Seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def standardize(ds):
    rename = {}
    if "valid_time" in ds.coords: rename["valid_time"] = "time"
    if "latitude" in ds.coords:   rename["latitude"] = "lat"
    if "longitude" in ds.coords:  rename["longitude"] = "lon"
    return ds.rename(rename)

def _scores(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)

def build_lead(start, end, lead, look_back, FEAT_STACK, sin_day, cos_day, n_cells, heatwave, split_train, split_val, n_times):
    h = look_back - 1 + lead
    X, y, p = [], [], []
    for c in range(n_cells):
        for t in range(start, end - h):
            cols = [f[t:t + look_back, c] for f in FEAT_STACK]
            cols += [sin_day[t:t + look_back], cos_day[t:t + look_back]]
            X.append(np.stack(cols, axis=1).ravel())
            y.append(int(heatwave[t + h, c]))
            p.append(int(heatwave[t + look_back - 1, c]))   # persistenza
    return np.array(X), np.array(y), np.array(p)

def main():
    parser = argparse.ArgumentParser(description="Addestra la pipeline di Early Warning usando i dati di train.py (daily weather).")
    parser.add_argument("--start-year", type=int, default=2015, help="Anno di inizio del dataset")
    parser.add_argument("--end-year", type=int, default=2025, help="Anno di fine del dataset")
    parser.add_argument("--epochs", type=int, default=40, help="Numero di epoche di addestramento per la LSTM")
    parser.add_argument("--batch-size", type=int, default=512, help="Dimensione del batch per la LSTM")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate per la LSTM")
    parser.add_argument("--look-back", type=int, default=7, help="Numero di giorni storici (look-back)")
    parser.add_argument("--lead", type=int, default=3, help="Orizzonte di previsione (giorni nel futuro)")
    parser.add_argument("--hidden-dim", type=int, default=48, help="Stato nascosto della LSTM")
    parser.add_argument("--use-synthetic", action="store_true", help="Usa dati sintetici di fallback")
    parser.add_argument("--data-dir", type=str, default="./data", help="Cartella dei dati")
    parser.add_argument("--results-dir", type=str, default="./results_early_warning", help="Cartella dei risultati locali")
    args = parser.parse_args()

    start_year = args.start_year
    end_year = args.end_year
    epochs = args.epochs
    batch_size = args.batch_size
    lr = args.lr
    look_back = args.look_back
    LEAD = args.lead
    hidden_dim = args.hidden_dim
    use_synthetic = args.use_synthetic
    data_dir = args.data_dir
    results_dir = args.results_dir

    if start_year > end_year:
        print("Errore: l'anno di inizio deve essere minore o uguale all'anno di fine.")
        sys.exit(1)

    print("=" * 60)
    print(f"PIPELINE DI TRAINING EARLY WARNING (DAILY WEATHER): {start_year} - {end_year}")
    print("=" * 60)
    print(f"Orizzonte previsione (lead): +{LEAD} giorni | Storico (look-back): {look_back} giorni")
    print(f"Parametri LSTM -> Epoche: {epochs} | Batch size: {batch_size} | LR: {lr} | Hidden: {hidden_dim}")

    # 1. Caricamento Dati (Stesso file di train.py)
    out_nc = f"{data_dir}/era5_daily_weather_{start_year}_{end_year}.nc"
    if not use_synthetic and not os.path.exists(out_nc):
        print(f"File '{out_nc}' non trovato. Procedo con dati sintetici (Fallback)...")
        use_synthetic = True

    if not use_synthetic:
        print(f"Caricamento dati reali da: {out_nc}...")
        ds = standardize(xr.open_dataset(out_nc))
        print("Dati caricati. Variabili disponibili:", list(ds.data_vars))
    else:
        print("Generazione dati sintetici per Early Warning...")
        times = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
        lats = np.array([45.0, 45.5, 46.0])
        lons = np.array([9.0, 9.5, 10.0])
        doy = times.dayofyear.values[:, None, None]
        base = 18 + 12 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        n = (len(times), len(lats), len(lons))
        rng = np.random.normal
        anom = base - base.mean()
        ds = xr.Dataset({
            "temperature": (["time","lat","lon"], (base + rng(0,2.0,n)).astype("float32")),
            "precipitation": (["time","lat","lon"], np.maximum(0, 1.5 + rng(0,3,n)).astype("float32")),
            "dewpoint": (["time","lat","lon"], (base - 6 + rng(0,2.0,n)).astype("float32")),
            "pressure": (["time","lat","lon"], (990 + 3*anom + rng(0,8,n)).astype("float32")),
            "msl": (["time","lat","lon"], (1015 + 3*anom + rng(0,8,n)).astype("float32")),
            "tcc": (["time","lat","lon"], np.clip(0.5 + rng(0,0.1,n), 0, 1).astype("float32")),
        }, coords={"time": times, "lat": lats, "lon": lons})

    # Stacking spaziale
    ds_stacked = ds.stack(cell=("lat", "lon"))
    times = pd.to_datetime(ds_stacked["time"].values)
    n_times = ds_stacked.sizes["time"]
    n_cells = ds_stacked.sizes["cell"]

    def arr(v):
        return ds_stacked[v].transpose("time", "cell").values

    # Estrazione Variabili Principali
    temperature = arr("temperature")
    precipitation = arr("precipitation")
    have_dew = "dewpoint" in ds_stacked.data_vars
    have_msl = "msl" in ds_stacked.data_vars
    have_tcc = "tcc" in ds_stacked.data_vars

    # Split cronologico proporzionale (70% Train, 15% Val, 15% Test)
    years_arr = times.year.values
    if start_year == 2015 and end_year == 2025:
        split_train = int((years_arr <= 2022).sum())  # 2015-2022 train
        split_val = int((years_arr <= 2023).sum())    # 2023 val, 2024-2025 test
    else:
        split_train = int(n_times * 0.7)
        split_val = int(n_times * 0.85)
        
    print(f"Splits -> Train: {split_train} giorni | Val: {split_val - split_train} giorni | Test: {n_times - split_val} giorni")

    # Labeling Heat Wave basato sulla temperatura media giornaliera (P90 climatologico + persistenza 3gg)
    threshold = np.percentile(temperature[:split_train], 90, axis=0)
    hot = temperature > threshold
    heatwave = np.zeros_like(hot, dtype=bool)
    heatwave[2:] = hot[2:] & hot[1:-1] & hot[:-2]
    print(f"Prevalenza canicole -> train: {heatwave[:split_train].mean():.3f} | val: {heatwave[split_train:split_val].mean():.3f} | test: {heatwave[split_val:].mean():.3f}")

    # 2. Feature Engineering
    doy_d = times.dayofyear.values
    sin_day = np.sin(2 * np.pi * doy_d / 365.25)
    cos_day = np.cos(2 * np.pi * doy_d / 365.25)

    def _clim(a):
        c = np.zeros_like(a)
        for d in range(1, 367):
            sel = doy_d == d
            sel_tr = sel.copy(); sel_tr[split_train:] = False
            if sel_tr.any():
                c[sel] = a[sel_tr].mean(axis=0)
        return c

    # Calcolo anomalie e margini
    temp_anom = temperature - _clim(temperature)
    margin = temperature - threshold[None, :]

    # Costruiamo il set di feature
    FEAT_STACK = [temperature, precipitation, temp_anom, margin]
    FEAT_NAMES = ["temperature", "precipitation", "temp_anom", "margin"]

    if have_dew:
        dewpoint = arr("dewpoint")
        humidity = temperature - dewpoint
        FEAT_STACK.append(humidity); FEAT_NAMES.append("humidity")
        FEAT_STACK.append(dewpoint); FEAT_NAMES.append("dewpoint")

    if have_msl:
        msl = arr("msl")
        msl_anom = msl - _clim(msl)
        FEAT_STACK.append(msl_anom); FEAT_NAMES.append("msl_anom")
        FEAT_STACK.append(msl); FEAT_NAMES.append("msl")

    if have_tcc:
        FEAT_STACK.append(arr("tcc")); FEAT_NAMES.append("tcc")

    if "wind_u" in ds_stacked.data_vars and "wind_v" in ds_stacked.data_vars:
        wind_u = arr("wind_u")
        wind_v = arr("wind_v")
        wind_speed = np.sqrt(wind_u**2 + wind_v**2)
        FEAT_STACK.append(wind_speed); FEAT_NAMES.append("wind_speed")
        FEAT_STACK.append(wind_u); FEAT_NAMES.append("wind_u")
        FEAT_STACK.append(wind_v); FEAT_NAMES.append("wind_v")

    n_feat = len(FEAT_STACK) + 2
    horizon = look_back - 1 + LEAD

    def build_dataset(start, end):
        X, y, t_idx, c_idx = [], [], [], []
        for c in range(n_cells):
            for t in range(start, end - horizon):
                cols = [f[t:t + look_back, c] for f in FEAT_STACK]
                cols += [sin_day[t:t + look_back], cos_day[t:t + look_back]]
                win = np.stack(cols, axis=1)
                X.append(win.ravel())
                tgt = t + horizon
                y.append(int(heatwave[tgt, c]))
                t_idx.append(tgt)
                c_idx.append(c)
        return np.array(X), np.array(y), np.array(t_idx), np.array(c_idx)

    X_train, y_train, t_train, c_train = build_dataset(0, split_train)
    X_val,   y_val,   t_val,   c_val   = build_dataset(split_train - look_back, split_val)
    X_test,  y_test,  t_test,  c_test  = build_dataset(split_val - look_back, n_times)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    X_test_scaled  = scaler.transform(X_test)

    # 3. Addestramento Modelli Scikit-Learn
    print("\nTraining dei classificatori Scikit-Learn...")
    log_clf = LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42)
    rnd_clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    svm_clf = SVC(gamma="scale", probability=True, class_weight="balanced", random_state=42)

    log_clf.fit(X_train_scaled, y_train)
    rnd_clf.fit(X_train_scaled, y_train)
    svm_clf.fit(X_train_scaled, y_train)

    log_pred, log_scores = log_clf.predict(X_test_scaled), log_clf.predict_proba(X_test_scaled)[:, 1]
    rf_pred, rf_scores = rnd_clf.predict(X_test_scaled), rnd_clf.predict_proba(X_test_scaled)[:, 1]
    svm_pred, svm_scores = svm_clf.predict(X_test_scaled), svm_clf.predict_proba(X_test_scaled)[:, 1]

    # 4. Addestramento Modello Recorrente PyTorch LSTM
    print("\nTraining della rete ricorrente PyTorch LSTM...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"LSTM Hardware: {device}")

    def to_seq(Xs):
        return torch.tensor(Xs.reshape(-1, look_back, n_feat), dtype=torch.float32)

    Xtr, ytr = to_seq(X_train_scaled), torch.tensor(y_train, dtype=torch.float32)
    Xva, yva = to_seq(X_val_scaled),   torch.tensor(y_val,   dtype=torch.float32)
    Xte       = to_seq(X_test_scaled)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=512, shuffle=True)
    val_loader   = DataLoader(TensorDataset(Xva, yva), batch_size=1024, shuffle=False)

    model = LSTMClassifier(n_feat, hidden_dim=hidden_dim).to(device)

    pos_weight = torch.tensor([(y_train == 0).sum() / max(1, (y_train == 1).sum())], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    patience = 6
    best_val_loss = float("inf")
    wait = 0
    best_wts = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            
        model.eval()
        vloss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                vloss += criterion(model(xb), yb).item() * xb.size(0)
        vloss /= len(val_loader.dataset)
        
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_wts = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping all'epoca {epoch+1}. Ripristino pesi migliori (Val Loss: {best_val_loss:.4f})")
                break

    model.load_state_dict(best_wts)

    model.eval()
    with torch.no_grad():
        lstm_scores = torch.sigmoid(model(Xte.to(device))).cpu().numpy()
    lstm_pred = (lstm_scores >= 0.5).astype(int)

    # 5. Tuning & Calibrazione
    print("\n" + "=" * 60)
    print("TUNING DEGLI IPERPARAMETRI E CALIBRAZIONE PROBABILITÀ...")
    print("=" * 60)
    X_tv = np.vstack([X_train_scaled, X_val_scaled])
    y_tv = np.concatenate([y_train, y_val])
    test_fold = np.r_[np.full(len(y_train), -1), np.zeros(len(y_val))]
    ps = PredefinedSplit(test_fold)

    grids = {
        "LogReg": (LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42),
                   {"C": [0.3, 1.0, 3.0]}),
        "RandomForest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
                         {"max_depth": [10, None], "min_samples_leaf": [1, 20]}),
        "SVM": (SVC(gamma="scale", class_weight="balanced", probability=False, random_state=42),
                {"C": [1.0, 10.0]}),
    }

    tuned = {}
    for name, (est, grid) in grids.items():
        print(f"\nAvvio Tuning per {name}...")
        # verbose=2 mostra informazioni sui vari fit eseguiti in GridSearchCV
        gs = GridSearchCV(est, grid, scoring="f1", cv=ps, refit=False, n_jobs=-1, verbose=2)
        gs.fit(X_tv, y_tv)
        print(f"  -> Migliori parametri per {name}: {gs.best_params_} (F1 Validation: {gs.best_score_:.3f})")
        print(f"  -> Esecuzione del Fit finale sul training set...")
        best = clone(est).set_params(**gs.best_params_)
        best.fit(X_train_scaled, y_train)
        tuned[name] = best
        print(f"  [OK] Training {name} completato.")

    op_name = max(tuned, key=lambda k: average_precision_score(y_val, _scores(tuned[k], X_val_scaled)))
    print(f"\nModello operativo scelto (miglior PR-AUC su validation): {op_name}")

    print(f"\nAvvio della Calibrazione di probabilità per il modello scelto ({op_name})...")
    print(f"Nota: Questo addestra {op_name} su 3 fold incrociate (Platt scaling). Potrebbe richiedere qualche minuto (soprattutto se SVM)...")
    op_model = CalibratedClassifierCV(tuned[op_name], method="sigmoid", cv=3).fit(X_train_scaled, y_train)
    print("  [OK] Calibrazione completata!")

    op_scores_test = op_model.predict_proba(X_test_scaled)[:, 1]
    val_scores = op_model.predict_proba(X_val_scaled)[:, 1]

    # Feature Importance RF
    rf_tuned = tuned["RandomForest"]
    imp = rf_tuned.feature_importances_
    imp_matrix = imp.reshape(look_back, n_feat)
    imp_by_feature = imp_matrix.sum(axis=0)
    imp_by_day = imp_matrix.sum(axis=1)

    # 6. Lead-Time Sweep
    print("\nEsecuzione dello sweep per Lead-Time...")
    leads = [1, 3, 5, 7, 10]
    model_f1_lead, persist_f1_lead = [], []
    for L in leads:
        Xtr_L, ytr_L, _      = build_lead(0, split_train, L, look_back, FEAT_STACK, sin_day, cos_day, n_cells, heatwave, split_train, split_val, n_times)
        Xte_L, yte_L, pte_L  = build_lead(split_val - look_back, n_times, L, look_back, FEAT_STACK, sin_day, cos_day, n_cells, heatwave, split_train, split_val, n_times)
        sc = StandardScaler().fit(Xtr_L)
        clf = LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42).fit(sc.transform(Xtr_L), ytr_L)
        pred = clf.predict(sc.transform(Xte_L))
        model_f1_lead.append(f1_score(yte_L, pred, zero_division=0))
        persist_f1_lead.append(f1_score(yte_L, pte_L, zero_division=0))

    # 7. Salvataggio risultati
    print("\n" + "=" * 60)
    print("SALVATAGGIO DEI DATI DI OUTPUT PER ANALISI LOCALE")
    print("=" * 60)
    os.makedirs(results_dir, exist_ok=True)

    np.save(f"{results_dir}/y_test.npy", y_test)
    np.save(f"{results_dir}/y_val.npy", y_val)
    
    np.save(f"{results_dir}/log_scores.npy", log_scores)
    np.save(f"{results_dir}/rf_scores.npy", rf_scores)
    np.save(f"{results_dir}/svm_scores.npy", svm_scores)
    np.save(f"{results_dir}/lstm_scores.npy", lstm_scores)
    
    np.save(f"{results_dir}/log_pred.npy", log_pred)
    np.save(f"{results_dir}/rf_pred.npy", rf_pred)
    np.save(f"{results_dir}/svm_pred.npy", svm_pred)
    np.save(f"{results_dir}/lstm_pred.npy", lstm_pred)
    
    np.save(f"{results_dir}/op_scores_test.npy", op_scores_test)
    np.save(f"{results_dir}/val_scores.npy", val_scores)
    
    np.save(f"{results_dir}/t_test.npy", t_test)
    np.save(f"{results_dir}/c_test.npy", c_test)
    np.save(f"{results_dir}/t_val.npy", t_val)
    np.save(f"{results_dir}/c_val.npy", c_val)
    
    np.save(f"{results_dir}/lats.npy", lats)
    np.save(f"{results_dir}/lons.npy", lons)
    np.save(f"{results_dir}/times.npy", times.values)
    
    # Salviamo temperature al posto di tmax/tmin/tmean per compatibilità EDA
    np.save(f"{results_dir}/tmax.npy", temperature)
    np.save(f"{results_dir}/tmin.npy", temperature)
    np.save(f"{results_dir}/tmean.npy", temperature)
    np.save(f"{results_dir}/temperature.npy", temperature)
    np.save(f"{results_dir}/precipitation.npy", precipitation)
    
    if have_dew:
        np.save(f"{results_dir}/dewpoint.npy", arr("dewpoint"))
    if have_msl:
        np.save(f"{results_dir}/msl.npy", arr("msl"))
    if have_tcc:
        np.save(f"{results_dir}/tcc.npy", arr("tcc"))
        
    np.save(f"{results_dir}/heatwave.npy", heatwave)
    np.save(f"{results_dir}/threshold.npy", threshold)
    
    np.save(f"{results_dir}/imp_by_feature.npy", imp_by_feature)
    np.save(f"{results_dir}/imp_by_day.npy", imp_by_day)
    
    np.save(f"{results_dir}/leads.npy", np.array(leads))
    np.save(f"{results_dir}/model_f1_lead.npy", np.array(model_f1_lead))
    np.save(f"{results_dir}/persist_f1_lead.npy", np.array(persist_f1_lead))
    
    torch.save(model.state_dict(), f"{results_dir}/lstm_model.pth")
    with open(f"{results_dir}/op_name.txt", "w") as f:
        f.write(op_name)
    with open(f"{results_dir}/op_model.pkl", "wb") as f:
        pickle.dump(op_model, f)
        
    print(f"[OK] Salvataggio completato in: '{results_dir}/'")

if __name__ == "__main__":
    main()
