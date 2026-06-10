import os
import sys
import gc
import copy
import argparse
import numpy as np
import pandas as pd
import xarray as xr

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Import the model architecture from model.py
from model import SpatioTemporalForecaster

# Set seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def create_sliding_windows(data, look_back, forecast_horizon, target_indices=[0, 1]):
    """
    Transforms the spatio-temporal dataset into sliding windows for multi-horizon forecasting.
    """
    n_times, n_lats, n_lons, n_features = data.shape
    n_samples = n_times - look_back - forecast_horizon + 1
    
    X = np.zeros((n_samples, look_back, n_lats, n_lons, n_features), dtype=np.float32)
    y = np.zeros((n_samples, forecast_horizon, n_lats, n_lons, len(target_indices)), dtype=np.float32)
    
    for t in range(n_samples):
        X[t] = data[t : t + look_back]
        y[t] = data[t + look_back : t + look_back + forecast_horizon, :, :, target_indices]
        
    return X, y

def main():
    parser = argparse.ArgumentParser(description="Addestra il modello spazio-temporale ConvGRU ed il Baseline Ridge.")
    parser.add_argument("--start-year", type=int, default=2023, help="Anno di inizio del dataset")
    parser.add_argument("--end-year", type=int, default=2025, help="Anno di fine del dataset")
    parser.add_argument("--epochs", type=int, default=20, help="Numero di epoche di addestramento")
    parser.add_argument("--batch-size", type=int, default=32, help="Dimensione del batch")
    parser.add_argument("--lr", type=float, default=0.002, help="Learning rate iniziale")
    parser.add_argument("--look-back", type=int, default=7, help="Numero di giorni di storico (look-back)")
    parser.add_argument("--horizon", type=int, default=14, help="Orizzonte di previsione in giorni")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Canali convoluzionali nascosti nel ConvGRU")
    parser.add_argument("--use-synthetic", action="store_true", help="Usa dati sintetici di fallback")
    parser.add_argument("--data-dir", type=str, default="./data", help="Cartella dei dati")
    parser.add_argument("--results-dir", type=str, default="./results_local", help="Cartella dei risultati locali")
    parser.add_argument("--ds", type=str, default="era5", help="DataSet da utilizzare (default era5)")
    args = parser.parse_args()

    # Hyperparameters
    start_year = args.start_year
    end_year = args.end_year
    epochs = args.epochs
    batch_size = args.batch_size
    lr = args.lr
    look_back = args.look_back
    forecast_horizon = args.horizon
    hidden_dim = args.hidden_dim
    use_synthetic = args.use_synthetic
    data_dir = args.data_dir
    results_dir = args.results_dir
    ds = args.ds

    if start_year > end_year:
        print("Errore: l'anno di inizio deve essere minore o uguale all'anno di fine.")
        sys.exit(1)

    print("=" * 60)
    print(f"PIPELINE DI TRAINING METEO: {start_year} - {end_year}")
    print("=" * 60)
    print(f"Orizzonte di previsione: {forecast_horizon} giorni | Finestra storica: {look_back} giorni")
    print(f"Epoche: {epochs} | Batch Size: {batch_size} | Learning Rate: {lr}")
    print(f"Dimensione Nascosta (Canali ConvGRU): {hidden_dim}")

    # 1. Carica il Dataset Aggregato
    try:
        if ds == "era5":
            out_nc = f"{data_dir}/era5_daily_weather_{start_year}_{end_year}.nc"
        else:
            out_nc = f"{data_dir}/{ds}"
    except Exception as e:
        print(f"Errore: {e}. Verrà ricalcolato o fallirà.")
        use_synthetic = True
        out_nc = None
    loaded_preaggregated = False

    if not use_synthetic and os.path.exists(out_nc):
        try:
            print(f"\nCaricamento del dataset giornaliero aggregato da: {out_nc}...")
            ds = xr.open_dataset(out_nc)
            n_lats, n_lons = len(ds.lat), len(ds.lon)
            n_times = len(ds.time)
            print(f"Dataset caricato con successo! Shape spaziale: ({n_lats}x{n_lons}) | Giorni: {n_times}")
            loaded_preaggregated = True
        except Exception as e:
            print(f"Errore caricamento dataset: {e}. Verrà ricalcolato o fallirà.")

    if not loaded_preaggregated:
        if not use_synthetic:
            print(f"\n[ERRORE] Il file aggregato '{out_nc}' non esiste.")
            print(f"Assicurati di aver scaricato i file ed eseguito 'aggregate.py {start_year} {end_year}' prima.")
            print("Per procedere con dati sintetici di prova, aggiungi l'opzione '--use-synthetic'.")
            sys.exit(1)
        else:
            print("\nGenerazione di dati sintetici di fallback...")
            times = pd.date_range(start=f'{start_year}-01-01', end=f'{end_year}-12-31', freq='D')
            lats = np.arange(35.0, 61.0, 1.0)
            lons = np.arange(-15.0, 26.0, 1.0)
            n_times, n_lats, n_lons = len(times), len(lats), len(lons)
            day_of_year = times.dayofyear.values[:, np.newaxis, np.newaxis]
            
            temperature = 12.0 + 12.0 * np.sin(2 * np.pi * day_of_year / 365.25) + np.random.normal(0, 4, (n_times, n_lats, n_lons))
            precipitation = np.maximum(0.0, 1.5 + np.random.exponential(2, (n_times, n_lats, n_lons)) * np.random.binomial(1, 0.3, (n_times, n_lats, n_lons)))
            
            ds = xr.Dataset(
                data_vars={
                    "temperature": (["time", "lat", "lon"], temperature.astype(np.float32)),
                    "precipitation": (["time", "lat", "lon"], precipitation.astype(np.float32)),
                },
                coords={"time": times, "lat": lats, "lon": lons}
            )
            print("Dataset sintetico creato con successo!")

    lats = ds.lat.values
    lons = ds.lon.values
    n_times = len(ds.time)

    # 2. Feature Engineering
    day_of_year_da = ds.time.dt.dayofyear
    ds['sin_day'] = np.sin(2 * np.pi * day_of_year_da / 365.25)
    ds['cos_day'] = np.cos(2 * np.pi * day_of_year_da / 365.25)

    if 'wind_u' in ds.data_vars and 'wind_v' in ds.data_vars:
        ds['wind_speed'] = np.sqrt(ds['wind_u']**2 + ds['wind_v']**2)
    else:
        ds['wind_speed'] = np.abs(np.random.normal(3, 1.5, ds['temperature'].shape)).astype(np.float32)

    if 'temperature' in ds.data_vars and 'dewpoint' in ds.data_vars:
        t_c = ds['temperature']
        td_c = ds['dewpoint']
        ds['rh'] = 100 * (np.exp((17.625 * td_c) / (243.04 + td_c)) / np.exp((17.625 * t_c) / (243.04 + t_c)))
        ds['rh'] = ds['rh'].clip(0, 100)
    else:
        ds['rh'] = np.random.uniform(30, 95, ds['temperature'].shape).astype(np.float32)

    feature_list = [f for f in [
        'temperature', 'precipitation', 'dewpoint', 'wind_u', 'wind_v',
        'pressure', 'msl', 'ssrd', 'tcc', 'wind_speed', 'rh'
    ] if f in ds.data_vars] + ['sin_day', 'cos_day']

    data_array = xr.concat([ds[f].broadcast_like(ds['temperature']) for f in feature_list], dim='feature')
    data_array = data_array.transpose('time', 'lat', 'lon', 'feature')
    data_numpy = data_array.values

    # 3. Sliding Windows & Splits
    train_idx = int(n_times * 0.7)
    val_idx = int(n_times * 0.85)

    train_data = data_numpy[:train_idx]
    val_data = data_numpy[train_idx - look_back : val_idx]
    test_data = data_numpy[val_idx - look_back :]

    X_train, y_train = create_sliding_windows(train_data, look_back, forecast_horizon)
    X_val, y_val = create_sliding_windows(val_data, look_back, forecast_horizon)
    X_test, y_test = create_sliding_windows(test_data, look_back, forecast_horizon)

    print(f"\nSplit Dati Temporali effettuato:")
    print(f" - X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
    print(f" - X_test shape:  {X_test.shape}  | y_test shape:  {y_test.shape}")

    # 4. Addestramento Ridge Baseline
    print("\n" + "=" * 60)
    print("ADDESTRAMENTO RIDGE REGRESSION BASELINE (CELL-BY-CELL)")
    print("=" * 60)
    
    n_targets = 2
    look_back_len = look_back
    n_feats = X_train.shape[-1]

    X_train_ridge_prep = np.transpose(X_train, (0, 2, 3, 1, 4))
    X_test_ridge_prep = np.transpose(X_test, (0, 2, 3, 1, 4))

    X_train_ridge = X_train_ridge_prep.reshape(-1, look_back_len * n_feats)
    X_test_ridge = X_test_ridge_prep.reshape(-1, look_back_len * n_feats)

    y_train_ridge_prep = np.transpose(y_train, (0, 2, 3, 1, 4))
    y_test_ridge_prep = np.transpose(y_test, (0, 2, 3, 1, 4))

    y_train_ridge = y_train_ridge_prep.reshape(-1, forecast_horizon * n_targets)
    y_test_ridge = y_test_ridge_prep.reshape(-1, forecast_horizon * n_targets)

    scaler_ridge = StandardScaler()
    X_train_ridge_scaled = scaler_ridge.fit_transform(X_train_ridge)
    X_test_ridge_scaled = scaler_ridge.transform(X_test_ridge)

    baseline_model = Ridge(alpha=1.0)
    baseline_model.fit(X_train_ridge_scaled, y_train_ridge)

    y_pred_flat = baseline_model.predict(X_test_ridge_scaled)
    y_pred_ridge_prep = y_pred_flat.reshape(X_test.shape[0], n_lats, n_lons, forecast_horizon, n_targets)
    y_pred_ridge = np.transpose(y_pred_ridge_prep, (0, 3, 1, 2, 4))

    mae_temp = mean_absolute_error(y_test[..., 0].ravel(), y_pred_ridge[..., 0].ravel())
    print(f"Ridge Baseline completato. MAE Temperatura: {mae_temp:.4f} °C")

    # Garbage collection per salvare memoria RAM
    del X_train_ridge, X_test_ridge, y_train_ridge, y_test_ridge, X_train_ridge_scaled, X_test_ridge_scaled, baseline_model, scaler_ridge
    if 'X_train_ridge_prep' in locals(): del X_train_ridge_prep
    if 'X_test_ridge_prep' in locals(): del X_test_ridge_prep
    if 'y_train_ridge_prep' in locals(): del y_train_ridge_prep
    if 'y_test_ridge_prep' in locals(): del y_test_ridge_prep
    gc.collect()

    # 5. Addestramento Deep Learning Spatio-Temporal Model (ConvGRU)
    print("\n" + "=" * 60)
    print("ADDESTRAMENTO MODELLO CONVGRU DEEP LEARNING")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Hardware utilizzato per l'addestramento: {device}")

    scaler = StandardScaler()
    X_train_flat_for_scale = X_train.reshape(-1, n_feats)
    scaler.fit(X_train_flat_for_scale)

    X_train_scaled_5d = scaler.transform(X_train_flat_for_scale).reshape(X_train.shape).astype(np.float32)
    X_val_scaled_5d = scaler.transform(X_val.reshape(-1, n_feats)).reshape(X_val.shape).astype(np.float32)
    X_test_scaled_5d = scaler.transform(X_test.reshape(-1, n_feats)).reshape(X_test.shape).astype(np.float32)

    y_train = y_train.astype(np.float32)
    y_val = y_val.astype(np.float32)
    y_test = y_test.astype(np.float32)

    del X_train_flat_for_scale, X_train, X_val, X_test
    gc.collect()

    # Tensor Dataset e DataLoader
    X_train_t = torch.from_numpy(X_train_scaled_5d)
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(X_val_scaled_5d)
    y_val_t = torch.from_numpy(y_val)
    X_test_t = torch.from_numpy(X_test_scaled_5d)
    y_test_t = torch.from_numpy(y_test)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    # Inizializzazione modello
    model = SpatioTemporalForecaster(
        input_dim=X_train_t.shape[-1], 
        hidden_dim=hidden_dim, 
        output_dim=2, 
        forecast_horizon=forecast_horizon
    ).to(device)

    # Ottimizzatore e Loss
    mean_temp_train = y_train[..., 0].mean()
    mean_precip_train = y_train[..., 1].mean()
    with torch.no_grad():
        model.dec_output_conv.bias[0] = float(mean_temp_train)
        model.dec_output_conv.bias[1] = float(mean_precip_train)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Modello ConvGRU pronto. Parametri totali: {total_params:,}")

    # Training Loop con Early Stopping
    patience = 8
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * batch_X.size(0)
        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        
        # Convalida
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                running_val_loss += loss.item() * batch_X.size(0)
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        
        scheduler.step(epoch_val_loss)
        print(f"  Epoca {epoch+1:02d}/{epochs} - Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping all'epoca {epoch+1}. Ripristino pesi migliori.")
                break

    model.load_state_dict(best_model_wts)

    # 6. Predizione finale per Test Set
    model.eval()
    y_pred_list = []
    test_loader = DataLoader(TensorDataset(X_test_t), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch_X in test_loader:
            inputs = batch_X[0].to(device)
            preds = model(inputs).cpu().numpy()
            y_pred_list.append(preds)
    y_pred_lstm = np.concatenate(y_pred_list, axis=0)

    # Valutazione Metriche ConvGRU
    mae_temp_lstm = mean_absolute_error(y_test[..., 0].ravel(), y_pred_lstm[..., 0].ravel())
    print(f"\nTraining ConvGRU completato. MAE Temperatura Test Set: {mae_temp_lstm:.4f} °C")

    # 7. Previsione Futura
    last_sequence = test_data[-look_back:]
    seq_batch = np.expand_dims(last_sequence, axis=0)
    seq_scaled_flat = scaler.transform(seq_batch.reshape(-1, n_feats))
    seq_scaled_5d = seq_scaled_flat.reshape(seq_batch.shape)
    
    with torch.no_grad():
        inputs_future = torch.tensor(seq_scaled_5d, dtype=torch.float32).to(device)
        predictions_future = model(inputs_future).cpu().numpy()[0]

    # 8. Salvataggio dei risultati per plotting locale
    print("\n" + "=" * 60)
    print("SALVATAGGIO DEI DATI PER PLOTTING/INFERENZA LOCALE")
    print("=" * 60)
    
    os.makedirs(results_dir, exist_ok=True)

    # Salva matrici di predizione
    np.save(f"{results_dir}/y_test.npy", y_test)
    np.save(f"{results_dir}/y_pred_lstm.npy", y_pred_lstm)
    np.save(f"{results_dir}/y_pred_ridge.npy", y_pred_ridge)
    np.save(f"{results_dir}/predictions_future.npy", predictions_future)
    np.save(f"{results_dir}/lats.npy", lats)
    np.save(f"{results_dir}/lons.npy", lons)

    # Salva i pesi del modello addestrato e lo scaler
    torch.save(model.state_dict(), f"{results_dir}/spatiotemporal_model.pth")
    import pickle
    with open(f"{results_dir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    np.save(f"{results_dir}/X_test_scaled.npy", X_test_scaled_5d)
    np.save(f"{results_dir}/last_sequence.npy", last_sequence)

    print(f"[OK] Risultati salvati con successo in '{results_dir}/'")
    print("Puoi scaricare questa cartella in locale per visualizzare i grafici o le animazioni.")

if __name__ == "__main__":
    main()
