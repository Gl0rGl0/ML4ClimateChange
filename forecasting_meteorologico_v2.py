#!/usr/bin/env python
# Codice estratto automaticamente dal notebook forecasting_meteorologico.ipynb
# Eseguibile direttamente da terminale per risparmiare memoria RAM.

# --- CELL INDEX 2 ---
# Python >= 3.7 is required
import sys
assert sys.version_info >= (3, 7)

# %load_ext autoreload
# %autoreload 2

# Common imports
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# To make the notebook's output stable across runs
np.random.seed(42)

# To plot pretty figures
# %matplotlib inline
import matplotlib as mpl
import matplotlib.pyplot as plt
plt.rc('font', size=14)
plt.rc('axes', labelsize=14, titlesize=14)
plt.rc('legend', fontsize=14)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)

DATA_YEAR = 2
DATA_END_YEAR = 2025
FORECAST_HORIZON = 4  # Orizzonte di previsione a lungo termine (4 settimane)

print("Setup completed successfully! FORECAST_HORIZON impostato a:", FORECAST_HORIZON)

# --- CELL INDEX 4 ---
# Definizione delle coordinate temporali e spaziali reali/sintetiche
import os
import xarray as xr
import pandas as pd
import numpy as np

use_synthetic = False
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)

DATA_YEAR = 2 
DATA_END_YEAR = 2025
out_nc = f"{data_dir}/era5_daily_weather_{DATA_END_YEAR-DATA_YEAR}_{DATA_END_YEAR}.nc"

# Controlla se possiamo caricare direttamente il dataset aggregato pre-esistente per risparmiare RAM
loaded_preaggregated = False
if not use_synthetic and os.path.exists(out_nc):
    try:
        print(f"Caricamento del dataset giornaliero già aggregato da: {out_nc}...")
        ds = xr.open_dataset(out_nc)
        n_lats, n_lons = len(ds.lat), len(ds.lon)
        n_times = len(ds.time)
        print(f"Dataset reale caricato con successo! Shape spaziale: ({n_lats}x{n_lons})")
        loaded_preaggregated = True
    except Exception as e:
        print(f"Errore caricamento dataset aggregato: {e}. Verrà ricalcolato.")

if not loaded_preaggregated:
    years = [str(y) for y in range(DATA_END_YEAR - DATA_YEAR, DATA_END_YEAR + 1)]
    semesters = [
        {"name": "sem1", "months": ["01", "02", "03", "04", "05", "06"]},
        {"name": "sem2", "months": ["07", "08", "09", "10", "11", "12"]}
    ]
    
    if not use_synthetic:
        try:
            from ecmwf.datastores import Client
            client = Client()
            collection_id = "reanalysis-era5-single-levels"
            
            print(f"Inizio download sequenziale a blocchi di 6 mesi ({len(years)} anni totali)...")
            
            for year in years:
                for sem in semesters:
                    target_file = f"{data_dir}/era5_{year}_{sem['name']}.nc"
                    if os.path.exists(target_file):
                        continue
                    print(f"-> Scaricamento {year} - {sem['name'].upper()} (Scala Europea)...")
                    request = {
                        "product_type": ["reanalysis"],
                        "variable": [
                            "2m_temperature", 
                            "total_precipitation",
                            "2m_dewpoint_temperature",
                            "10m_u_component_of_wind",
                            "10m_v_component_of_wind",
                            "surface_pressure",
                            "mean_sea_level_pressure",
                            "surface_solar_radiation_downwards",
                            "total_cloud_cover"
                        ],
                        "year": [year],
                        "month": sem["months"],
                        "day": [f"{i:02d}" for i in range(1, 32)],
                        "time": ["00:00", "06:00", "12:00", "18:00"],
                        "area": [60.0, -15.0, 35.0, 25.0], 
                        "grid": [1.0, 1.0],                
                        "data_format": "netcdf",
                        "download_format": "unarchived"
                    }
                    client.retrieve(collection_id, request, target=target_file)
                    print(f"   Blocco {year} - {sem['name'].upper()} completato!")
            
            print("\nCaricamento e unione automatica di tutti i file NetCDF semestrali...")
            files_to_open = [f"{data_dir}/era5_{year}_{sem['name']}.nc" for year in years for sem in semesters]
            ds_raw = xr.open_mfdataset(files_to_open, combine="by_coords")
        except Exception as e:
            print("\n" + "="*80)
            print(f"WARNING: Errore durante il download o l'unione dei dati reali: {e}")
            print("Verranno generati dati sintetici di fallback per mantenere funzionante il notebook.")
            print("="*80 + "\n")
            use_synthetic = True
            
    if use_synthetic:
        times = pd.date_range(start=f'{DATA_END_YEAR-DATA_YEAR}-01-01', end=f'{DATA_END_YEAR}-12-31', freq='D')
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
        print("Dataset Xarray sintetico (Macro) creato con successo!")
    else:
        print("Elaborazione dei dati reali ERA5 (Scala Europea)...")
        if "temperature" in ds_raw.data_vars:
            ds = ds_raw
        else:
            temp_daily = ds_raw["t2m"].resample(time="D").mean() - 273.15
            precip_daily = (ds_raw["tp"] * 1000.0).resample(time="D").sum()
            dew_daily = ds_raw["d2m"].resample(time="D").mean() - 273.15
            wind_u_daily = ds_raw["u10"].resample(time="D").mean()
            wind_v_daily = ds_raw["v10"].resample(time="D").mean()
            press_daily = (ds_raw["sp"] / 100.0).resample(time="D").mean()
            msl_daily = (ds_raw["msl"] / 100.0).resample(time="D").mean()
            ssrd_daily = ds_raw["ssrd"].resample(time="D").mean()
            tcc_daily = ds_raw["tcc"].resample(time="D").mean()
            ds = xr.Dataset(
                data_vars={
                    "temperature": (["time", "lat", "lon"], temp_daily.values.astype(np.float32)),
                    "precipitation": (["time", "lat", "lon"], precip_daily.values.astype(np.float32)),
                    "dewpoint": (["time", "lat", "lon"], dew_daily.values.astype(np.float32)),
                    "wind_u": (["time", "lat", "lon"], wind_u_daily.values.astype(np.float32)),
                    "wind_v": (["time", "lat", "lon"], wind_v_daily.values.astype(np.float32)),
                    "pressure": (["time", "lat", "lon"], press_daily.values.astype(np.float32)),
                    "msl": (["time", "lat", "lon"], msl_daily.values.astype(np.float32)),
                    "ssrd": (["time", "lat", "lon"], ssrd_daily.values.astype(np.float32)),
                    "tcc": (["time", "lat", "lon"], tcc_daily.values.astype(np.float32)),
                },
                coords={"time": temp_daily.time.values, "lat": temp_daily.lat.values, "lon": temp_daily.lon.values}
            )
        n_lats, n_lons = len(ds.lat), len(ds.lon)
        n_times = len(ds.time)
        print(f"Dataset Xarray reale creato con successo! Shape spaziale: ({n_lats}x{n_lons})")
        if not os.path.exists(out_nc):
            ds.to_netcdf(out_nc)
            print(f"\nSalvataggio del dataset giornaliero aggregato in: {out_nc}...")

print(ds)

# --- RISAMPILAMENTO SETTIMANALE (Stile Sub-Seasonal) ---
print("\nApplicazione del risampilamento a medie settimanali (Weekly Averages)...")
# Calcoliamo la media settimanale per tutte le variabili
ds_weekly = ds.resample(time="W").mean()
# Per la precipitazione, calcoliamo la somma settimanale (totale millimetri caduti) per correttezza fisica
if "precipitation" in ds.data_vars:
    ds_weekly["precipitation"] = ds["precipitation"].resample(time="W").sum()

# Sostituiamo ds con il dataset settimanale
ds = ds_weekly
n_times = len(ds.time)
print(f"Dataset riscalato a livello settimanale. Nuova dimensione temporale: {n_times} settimane.")
print(ds)

# Assicuriamo la definizione globale di coordinate per il plotting
lats = ds.lat.values
lons = ds.lon.values

# --- CELL INDEX 6 ---
# 1. Feature Engineering Fisico e Ciclico
day_of_year_da = ds.time.dt.dayofyear
ds['sin_day'] = np.sin(2 * np.pi * day_of_year_da / 365.25)
ds['cos_day'] = np.cos(2 * np.pi * day_of_year_da / 365.25)

# Calcolo delle nuove feature fisiche richieste
# Velocità del vento: sqrt(wind_u^2 + wind_v^2)
if 'wind_u' in ds.data_vars and 'wind_v' in ds.data_vars:
    ds['wind_speed'] = np.sqrt(ds['wind_u']**2 + ds['wind_v']**2)
else:
    # Fallback per dati sintetici
    ds['wind_speed'] = np.abs(np.random.normal(3, 1.5, ds['temperature'].shape)).astype(np.float32)

# Umidità Relativa (RH): basata su temperatura e dewpoint (Magnus-Tetens)
if 'temperature' in ds.data_vars and 'dewpoint' in ds.data_vars:
    t_c = ds['temperature']
    td_c = ds['dewpoint']
    # Formula di Magnus-Tetens modificata
    ds['rh'] = 100 * (np.exp((17.625 * td_c) / (243.04 + td_c)) / np.exp((17.625 * t_c) / (243.04 + t_c)))
    # Clip tra 0 e 100 per sicurezza fisica
    ds['rh'] = ds['rh'].clip(0, 100)
else:
    # Fallback per dati sintetici
    ds['rh'] = np.random.uniform(30, 95, ds['temperature'].shape).astype(np.float32)

# 2. Conservazione della struttura spaziale (Nessun appiattimento/stacking)
# Feature fisiche e cicliche da includere
feature_list = [f for f in [
    'temperature', 'precipitation', 'dewpoint', 'wind_u', 'wind_v',
    'pressure', 'msl', 'ssrd', 'tcc', 'wind_speed', 'rh'
] if f in ds.data_vars] + ['sin_day', 'cos_day']

# Xarray effettua il broadcasting automatico delle variabili temporali cicliche a livello spaziale
data_array = xr.concat([ds[f].broadcast_like(ds['temperature']) for f in feature_list], dim='feature')

# Trasponiamo in (time, lat, lon, feature) per preservare la struttura geografica 2D
data_array = data_array.transpose('time', 'lat', 'lon', 'feature')
data_numpy = data_array.values  # Estrazione come array NumPy

# 3. Funzione di sliding window multi-horizon spaziale
def create_sliding_windows(data, look_back, forecast_horizon, target_indices=[0, 1]):
    """
    Trasforma il dataset spaziale in campioni per il forecasting spazio-temporale multi-horizon.
    """
    n_times, n_lats, n_lons, n_features = data.shape
    n_samples = n_times - look_back - forecast_horizon + 1
    
    X = np.zeros((n_samples, look_back, n_lats, n_lons, n_features), dtype=np.float32)
    y = np.zeros((n_samples, forecast_horizon, n_lats, n_lons, len(target_indices)), dtype=np.float32)
    
    for t in range(n_samples):
        X[t] = data[t : t + look_back]
        # Target: sequenza di lunghezza forecast_horizon a partire da t + look_back
        y[t] = data[t + look_back : t + look_back + forecast_horizon, :, :, target_indices]
        
    return X, y

print(f"Data array NumPy preparato con shape: {data_numpy.shape} (Time, Lat, Lon, Features)")
print(f"Features incluse: {feature_list}")

# --- CELL INDEX 8 ---
look_back = 4  # Finestra temporale di 4 settimane

# Calcolo degli indici per lo split cronologico (70% Train, 15% Val, 15% Test)
train_idx = int(n_times * 0.7)
val_idx = int(n_times * 0.85)

# Split dei dati lungo la dimensione temporale considerando l'overlap per look_back e forecast_horizon
train_data = data_numpy[:train_idx, :, :, :]
val_data = data_numpy[train_idx - look_back : val_idx, :, :, :]
test_data = data_numpy[val_idx - look_back :, :, :, :]

# Generazione delle finestre temporali 5D
X_train, y_train = create_sliding_windows(train_data, look_back, FORECAST_HORIZON)
X_val, y_val = create_sliding_windows(val_data, look_back, FORECAST_HORIZON)
X_test, y_test = create_sliding_windows(test_data, look_back, FORECAST_HORIZON)

print("Split cronologico completato (70% Train, 15% Val, 15% Test):")
print(f" - X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
print(f" - X_val shape:   {X_val.shape}   | y_val shape:   {y_val.shape}")
print(f" - X_test shape:  {X_test.shape}  | y_test shape:  {y_test.shape}")
print(f" - Numero totale di campioni di addestramento: {X_train.shape[0]}")
print(f" - Numero totale di campioni di convalida:    {X_val.shape[0]}")
print(f" - Numero totale di campioni di test:         {X_test.shape[0]}")

# --- CELL INDEX 10 ---
# Appiattimento delle dimensioni spaziali e temporali per Ridge Baseline cella-per-cella
# Questo previene l'allocazione di una matrice di pesi da 23 GB che manderebbe in crash Killed la RAM
n_samples_train, look_back_len, n_lats, n_lons, n_feats = X_train.shape[0], look_back, len(ds.lat), len(ds.lon), X_train.shape[-1]
forecast_len = FORECAST_HORIZON
n_targets = 2

# Trasponiamo per posizionare le dimensioni lat/lon insieme ai campioni
X_train_ridge_prep = np.transpose(X_train, (0, 2, 3, 1, 4))
X_test_ridge_prep = np.transpose(X_test, (0, 2, 3, 1, 4))

# Appiattiamo lat/lon nella dimensione dei campioni, e look_back/features nella dimensione delle feature
X_train_ridge = X_train_ridge_prep.reshape(-1, look_back_len * n_feats)
X_test_ridge = X_test_ridge_prep.reshape(-1, look_back_len * n_feats)

# Facciamo lo stesso per il target y
y_train_ridge_prep = np.transpose(y_train, (0, 2, 3, 1, 4))
y_test_ridge_prep = np.transpose(y_test, (0, 2, 3, 1, 4))

y_train_ridge = y_train_ridge_prep.reshape(-1, forecast_len * n_targets)
y_test_ridge = y_test_ridge_prep.reshape(-1, forecast_len * n_targets)

print(f"Shape degli input per Ridge Baseline (cella per cella):")
print(f" - X_train_ridge: {X_train_ridge.shape} | y_train_ridge: {y_train_ridge.shape}")
print(f" - X_test_ridge:  {X_test_ridge.shape}  | y_test_ridge:  {y_test_ridge.shape}")

# Standardizzazione delle feature per Ridge
scaler_ridge = StandardScaler()
X_train_ridge_scaled = scaler_ridge.fit_transform(X_train_ridge)
X_test_ridge_scaled = scaler_ridge.transform(X_test_ridge)

# Addestramento Ridge Regressor
baseline_model = Ridge(alpha=1.0)
baseline_model.fit(X_train_ridge_scaled, y_train_ridge)

# Predizione sul test set
y_pred_flat = baseline_model.predict(X_test_ridge_scaled)

# Ricostruzione della struttura 5D originaria per allinearla a y_test
y_pred_ridge_prep = y_pred_flat.reshape(X_test.shape[0], n_lats, n_lons, forecast_len, n_targets)
y_pred_ridge = np.transpose(y_pred_ridge_prep, (0, 3, 1, 2, 4)) # Assicuriamo shape corretta: (batch, forecast_horizon, lat, lon, targets)

# Valutazione metriche medie sull'intero orizzonte di forecast usando .ravel() per evitare l'errore 4D
mae_temp = mean_absolute_error(y_test[..., 0].ravel(), y_pred_ridge[..., 0].ravel())
mse_temp = mean_squared_error(y_test[..., 0].ravel(), y_pred_ridge[..., 0].ravel())

mae_precip = mean_absolute_error(y_test[..., 1].ravel(), y_pred_ridge[..., 1].ravel())
mse_precip = mean_squared_error(y_test[..., 1].ravel(), y_pred_ridge[..., 1].ravel())

print("\n=== RISULTATI VALUTAZIONE BASELINE (RIDGE REGRESSION MULTI-HORIZON) ===")
print(f"Temperatura (°C) (Media su orizzonte di {FORECAST_HORIZON} settimane):")
print(f"  - Mean Absolute Error (MAE): {mae_temp:.4f} °C")
print(f"  - Mean Squared Error (MSE):  {mse_temp:.4f} °C²")
print(f"Precipitazioni (mm) (Media su orizzonte di {FORECAST_HORIZON} settimane):")
print(f"  - Mean Absolute Error (MAE): {mae_precip:.4f} mm")
print(f"  - Mean Squared Error (MSE):  {mse_precip:.4f} mm²")

# Liberazione aggressiva della memoria RAM mantenendo test_data che serve per la cella finale
del X_train_ridge, X_test_ridge, y_train_ridge, y_test_ridge, X_train_ridge_scaled, X_test_ridge_scaled, baseline_model, scaler_ridge
if 'X_train_ridge_prep' in locals(): del X_train_ridge_prep
if 'X_test_ridge_prep' in locals(): del X_test_ridge_prep
if 'y_train_ridge_prep' in locals(): del y_train_ridge_prep
if 'y_test_ridge_prep' in locals(): del y_test_ridge_prep
if 'data_numpy' in locals(): del data_numpy
if 'data_array' in locals(): del data_array
if 'train_data' in locals(): del train_data
if 'val_data' in locals(): del val_data
import gc
gc.collect()

# --- CELL INDEX 13 ---
# 5. Modello Deep Learning Spazio-Temporale PyTorch
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import copy

# Rilevamento dinamico dell'hardware disponibile per supportare sia CPU che GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Hardware rilevato per l'addestramento: {device}")

# --- CELL INDEX 15 ---
# 1. Definizione dell'architettura Spazio-Temporale Autoregressiva (ConvGRU Encoder-Decoder)
# Questo modello propaga esplicitamente l'informazione nello spazio e nel tempo giorno per giorno nel futuro,
# permettendo di modellare il movimento (advezione) realistico delle ondate di calore e perturbazioni.

class ConvGRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super(ConvGRUCell, self).__init__()
        self.padding = kernel_size // 2
        # Gate combinati (Reset 'r' e Update 'z') in un'unica convoluzione 2D
        self.conv_gates = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=self.padding)
        # Candidato stato nascosto (h_tilde)
        self.conv_candidate = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=self.padding)
        
    def forward(self, x, h):
        # x: (batch, input_dim, H, W)
        # h: (batch, hidden_dim, H, W)
        combined = torch.cat([x, h], dim=1)
        gates = self.conv_gates(combined)
        r_gate, z_gate = torch.chunk(gates, 2, dim=1)
        
        r_gate = torch.sigmoid(r_gate)
        z_gate = torch.sigmoid(z_gate)
        
        combined_candidate = torch.cat([x, r_gate * h], dim=1)
        h_tilde = torch.tanh(self.conv_candidate(combined_candidate))
        
        next_h = (1 - z_gate) * h + z_gate * h_tilde
        return next_h

class ConvGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super(ConvGRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.cell = ConvGRUCell(input_dim, hidden_dim, kernel_size)
        
    def forward(self, x, return_sequence=False):
        # x: (batch, timesteps, features, H, W)
        batch_size, timesteps, _, H, W = x.shape
        device = x.device
        h = torch.zeros(batch_size, self.hidden_dim, H, W, device=device)
        
        outputs = []
        for t in range(timesteps):
            h = self.cell(x[:, t], h)
            if return_sequence:
                outputs.append(h)
                
        if return_sequence:
            return torch.stack(outputs, dim=1), h
        return h

class StackedConvGRU(nn.Module):
    def __init__(self, in_dim, hidden_dims, kernel_size=3):
        super(StackedConvGRU, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            layer_in_dim = in_dim if i == 0 else hidden_dims[i-1]
            self.layers.append(ConvGRU(layer_in_dim, hidden_dims[i], kernel_size))
            
    def forward(self, x):
        # x: (batch, timesteps, in_dim, H, W)
        h_list = []
        current_input = x
        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1:
                current_input, h = layer(current_input, return_sequence=True)
            else:
                h = layer(current_input, return_sequence=False)
            h_list.append(h)
        return h_list  # Restituisce lo stato finale per ciascun livello: [h_0, h_1, ...]

class StackedConvGRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dims, kernel_size=3):
        super(StackedConvGRUCell, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            layer_in_dim = input_dim if i == 0 else hidden_dims[i-1]
            self.layers.append(ConvGRUCell(layer_in_dim, hidden_dims[i], kernel_size))
            
    def forward(self, x, states):
        # x: (batch, input_dim, H, W)
        # states: lista di stati nascosti di ciascun livello [h_0, h_1, ...]
        new_states = []
        current_input = x
        for i, layer in enumerate(self.layers):
            h_new = layer(current_input, states[i])
            new_states.append(h_new)
            current_input = h_new
        return current_input, new_states

class SpatioTemporalForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, forecast_horizon, target_mean=None, target_std=None):
        super(SpatioTemporalForecaster, self).__init__()
        self.forecast_horizon = forecast_horizon
        self.output_dim = output_dim
        
        # Inizializzazione parametri di scaling per la consistenza dell'autoregressione (stile GenCast)
        if target_mean is None:
            target_mean = [0.0, 0.0]
        if target_std is None:
            target_std = [1.0, 1.0]
            
        self.register_buffer('target_mean', torch.tensor(target_mean, dtype=torch.float32))
        self.register_buffer('target_std', torch.tensor(target_std, dtype=torch.float32))
        
        # Gestione di hidden_dim singolo intero o lista di interi
        if isinstance(hidden_dim, int):
            self.hidden_dims = [hidden_dim]
        else:
            self.hidden_dims = list(hidden_dim)
            
        # Spatial Encoder CNN: se più livelli, crea una CNN a più strati
        enc_cnn_layers = []
        in_c = input_dim
        for h_dim in self.hidden_dims:
            enc_cnn_layers.append(nn.Conv2d(in_c, h_dim, kernel_size=3, padding=1))
            enc_cnn_layers.append(nn.ReLU())
            in_c = h_dim
        self.enc_cnn = nn.Sequential(*enc_cnn_layers)
        
        # Temporal Encoder: Stacked ConvGRU spaziale che riassume lo storico
        self.enc_gru = StackedConvGRU(self.hidden_dims[-1], self.hidden_dims, kernel_size=3)
        
        # Temporal Decoder: Stacked ConvGRUCell che propaga lo stato nel futuro giorno per giorno
        self.dec_cell = StackedConvGRUCell(output_dim, self.hidden_dims, kernel_size=3)
        
        # Spatial Decoder Output: CNN che ricostruisce i delta (residui) dall'ultimo livello nascosto
        # In GenCast, l'output del denoiser rappresenta il cambiamento residuale
        self.dec_output_conv = nn.Conv2d(self.hidden_dims[-1], output_dim, kernel_size=3, padding=1)
        
    def forward(self, x):
        # x shape: (batch_size, timesteps, lat, lon, features)
        batch_size, timesteps, lat, lon, features = x.shape
        device = x.device
        
        # Trasponiamo a (B, T, C, H, W)
        x = x.permute(0, 1, 4, 2, 3)
        
        # ENCODER
        x_flat = x.reshape(batch_size * timesteps, features, lat, lon)
        spatial_feats = self.enc_cnn(x_flat)
        spatial_feats = spatial_feats.reshape(batch_size, timesteps, self.hidden_dims[-1], lat, lon)
        
        # Otteniamo la lista degli stati iniziali per ciascun livello del decoder
        states = self.enc_gru(spatial_feats)  # Lista di tensori: [h_0, h_1, ...]
        
        # L'input iniziale per il decoder è l'ultimo frame noto dei target (Temperatura e Precipitazioni a tempo t)
        # Questo input iniziale è scalato (deriva da x)
        dec_input_scaled = x[:, -1, :self.output_dim, :, :]
        
        # Descaliamo per inizializzare il valore fisico dello stato corrente su cui accumulare i delta
        mean_buf = self.target_mean.view(1, -1, 1, 1)
        std_buf = self.target_std.view(1, -1, 1, 1)
        
        current_state = dec_input_scaled * std_buf + mean_buf
        
        preds_list = []
        
        # DECODER AUTOREGRESSIVO RESIDUALE (Stile GenCast)
        for d in range(self.forecast_horizon):
            # La cella del decoder riceve in input lo stato SCALATO del passo precedente
            dec_out, states = self.dec_cell(dec_input_scaled, states)
            
            # Genera il delta residuo (in scala fisica non scalata)
            delta = self.dec_output_conv(dec_out)
            
            # Stato successivo (non scalato) = stato precedente + delta
            next_state = current_state + delta
            preds_list.append(next_state)
            
            # Aggiorna per il passo successivo
            current_state = next_state
            
            # Scaliamo lo stato per darlo in input alla cella ConvGRU al prossimo passo, 
            # garantendo coerenza di scala nell'autoregressione
            next_state_scaled = (next_state - mean_buf) / std_buf
            dec_input_scaled = next_state_scaled.detach() if not self.training else next_state_scaled
            
        # Stack lungo l'orizzonte temporale futuro: (batch_size, forecast_horizon, output_dim, lat, lon)
        preds = torch.stack(preds_list, dim=1)
        
        # Riposizioniamo le dimensioni: (batch_size, forecast_horizon, lat, lon, targets)
        preds = preds.permute(0, 1, 3, 4, 2)
        return preds


# --- CELL INDEX 17 ---
# 2. Standard Scaling multidimensionale per tensori 5D
n_features = X_train.shape[-1]
scaler = StandardScaler()

# Adattiamo lo scaler su X_train appiattendo temporaneamente
X_train_flat_for_scale = X_train.reshape(-1, n_features)
scaler.fit(X_train_flat_for_scale)

# Trasformiamo e creiamo gli array float32 per risparmiare memoria (i float64 consumano il doppio!)
X_train_scaled_5d = scaler.transform(X_train_flat_for_scale).reshape(X_train.shape).astype(np.float32)
X_val_scaled_5d = scaler.transform(X_val.reshape(-1, n_features)).reshape(X_val.shape).astype(np.float32)
X_test_scaled_5d = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape).astype(np.float32)

y_train = y_train.astype(np.float32)
y_val = y_val.astype(np.float32)
y_test = y_test.astype(np.float32)

# Liberazione delle copie non scalate e degli array di appoggio
del X_train_flat_for_scale, X_train, X_val, X_test
import gc
gc.collect()

# Conversione Zero-Copy in PyTorch (nessuna allocazione di memoria aggiuntiva)
X_train_t = torch.from_numpy(X_train_scaled_5d)
y_train_t = torch.from_numpy(y_train)
X_val_t = torch.from_numpy(X_val_scaled_5d)
y_val_t = torch.from_numpy(y_val)
X_test_t = torch.from_numpy(X_test_scaled_5d)
y_test_t = torch.from_numpy(y_test)

# Configurazione del DataLoader con batch size ottimale
batch_size = 32  # Batch size ridotta a 32 per aumentare le iterazioni di ottimizzazione per epoca
train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataset = TensorDataset(X_val_t, y_val_t)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

print("Tensori pronti per l'addestramento:")
print(f" - X_train_t shape: {X_train_t.shape} | y_train_t shape: {y_train_t.shape}")
print(f" - Batch size: {batch_size} | Dispositivo di addestramento: {device}")

# --- CELL INDEX 19 ---
# 3. Inizializzazione del modello, loss ed ottimizzatore
# Calcolo dei parametri di scaling fisici per la normalizzazione interna (Stile GenCast)
mean_targets = [float(y_train[..., 0].mean()), float(y_train[..., 1].mean())]
std_targets = [float(y_train[..., 0].std()), float(y_train[..., 1].std())]

model = SpatioTemporalForecaster(
    input_dim=X_train_t.shape[-1], 
    hidden_dim=32,      # 32 canali convoluzionali
    output_dim=2, 
    forecast_horizon=FORECAST_HORIZON,
    target_mean=mean_targets,
    target_std=std_targets
).to(device)

# Inizializzazione del bias dell'ultimo layer convoluzionale a 0.0 (poiché predice i delta residuali, non i valori assoluti)
with torch.no_grad():
    model.dec_output_conv.bias[0] = 0.0
    model.dec_output_conv.bias[1] = 0.0

criterion = nn.MSELoss()  # MSE Loss velocizza la convergenza della temperatura assoluta
optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)  # LR aumentato a 0.002
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

# Stampa del numero totale di parametri del modello per verifica
total_params = sum(p.numel() for p in model.parameters())
print(f"Modello inizializzato con successo! Numero totale di parametri: {total_params:,}")

# 4. Loop di addestramento con Early Stopping
epochs = 20
patience = 8
best_val_loss = float('inf')
patience_counter = 0
best_model_wts = copy.deepcopy(model.state_dict())

train_losses = []
val_losses = []

print(f"Inizio addestramento del modello spazio-temporale su: {device}...")
for epoch in range(epochs):
    # Training phase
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
    train_losses.append(epoch_train_loss)
    
    # Validation phase
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            running_val_loss += loss.item() * batch_X.size(0)
    epoch_val_loss = running_val_loss / len(val_loader.dataset)
    val_losses.append(epoch_val_loss)
    
    scheduler.step(epoch_val_loss)
    
    if (epoch + 1) % 2 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:2d}/{epochs} - Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")
        
    # Check Early Stopping
    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        best_model_wts = copy.deepcopy(model.state_dict())
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"  Early stopping all'epoca {epoch+1}. Ripristino dei migliori pesi (Val Loss migliore: {best_val_loss:.4f})")
            break

model.load_state_dict(best_model_wts)

# --- CELL INDEX 21 ---
# 5. Plot delle curve di loss
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.title("Curve di Apprendimento (Loss Huber)")
plt.xlabel("Epoca")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()


# --- CELL INDEX 23 ---
# 6. Predizione sul test set e valutazione delle metriche spazio-temporali
model.eval()
with torch.no_grad():
    y_pred_list = []
    test_loader = DataLoader(TensorDataset(X_test_t), batch_size=batch_size, shuffle=False)
    for batch_X in test_loader:
        inputs = batch_X[0].to(device)
        preds = model(inputs).cpu().numpy()
        y_pred_list.append(preds)
    y_pred_lstm = np.concatenate(y_pred_list, axis=0)

# Calcolo MAE ed MSE per temperatura e pioggia usando .ravel() per evitare errori dimensionali 4D
mae_temp_lstm = mean_absolute_error(y_test[..., 0].ravel(), y_pred_lstm[..., 0].ravel())
mse_temp_lstm = mean_squared_error(y_test[..., 0].ravel(), y_pred_lstm[..., 0].ravel())
mae_precip_lstm = mean_absolute_error(y_test[..., 1].ravel(), y_pred_lstm[..., 1].ravel())
mse_precip_lstm = mean_squared_error(y_test[..., 1].ravel(), y_pred_lstm[..., 1].ravel())

print("=== CONFRONTO METRICHE SUL TEST SET (PREDIZIONE MULTI-HORIZON) ===")
print(f"Temperatura (°C) (Media su orizzonte di {FORECAST_HORIZON} settimane):")
print(f"  - Ridge Baseline    -> MAE: {mae_temp:.4f} °C | MSE: {mse_temp:.4f} °C²")
print(f"  - SpatioTemp Model  -> MAE: {mae_temp_lstm:.4f} °C | MSE: {mse_temp_lstm:.4f} °C²")
print(f"Precipitazioni (mm) (Media su orizzonte di {FORECAST_HORIZON} settimane):")
print(f"  - Ridge Baseline    -> MAE: {mae_precip:.4f} mm | MSE: {mse_precip:.4f} mm²")
print(f"  - SpatioTemp Model  -> MAE: {mae_precip_lstm:.4f} mm | MSE: {mse_precip_lstm:.4f} mm²")

# --- CELL INDEX 25 ---
# 7. Estrazione delle serie storiche per una singola cella per il plotting
cell_idx = 0  # Prima cella della griglia
lat_val = lats[cell_idx // n_lons]
lon_val = lons[cell_idx % n_lons]
lead_time_plot = 2  # Giorno +3 nel futuro (0-indexed: 2)

lat_idx = cell_idx // n_lons
lon_idx = cell_idx % n_lons

actual_temp = y_test[:, lead_time_plot, lat_idx, lon_idx, 0]
pred_temp_ridge = y_pred_ridge[:, lead_time_plot, lat_idx, lon_idx, 0]
pred_temp_lstm = y_pred_lstm[:, lead_time_plot, lat_idx, lon_idx, 0]

actual_precip = y_test[:, lead_time_plot, lat_idx, lon_idx, 1]
pred_precip_ridge = y_pred_ridge[:, lead_time_plot, lat_idx, lon_idx, 1]
pred_precip_lstm = y_pred_lstm[:, lead_time_plot, lat_idx, lon_idx, 1]

plot_days = min(30, len(actual_temp))
time_axis = range(plot_days)

plt.figure(figsize=(14, 8))

# Subplot Temperatura
plt.subplot(2, 1, 1)
plt.plot(time_axis, actual_temp[-plot_days:], "k-o", label="Reale", linewidth=2)
plt.plot(time_axis, pred_temp_ridge[-plot_days:], "r--", label="Predizione Ridge Baseline", linewidth=1.5)
plt.plot(time_axis, pred_temp_lstm[-plot_days:], "g-.", label="Predizione SpatioTemp CNN-GRU", linewidth=1.5)
plt.title(f"Confronto Temp (Lead-Time: +{lead_time_plot+1} sett.) - Cella (Lat: {lat_val:.2f}, Lon: {lon_val:.2f})")
plt.ylabel("Temperatura (°C)")
plt.legend()
plt.grid(True)

# Subplot Precipitazioni
plt.subplot(2, 1, 2)
plt.bar(np.array(time_axis) - 0.2, actual_precip[-plot_days:], width=0.2, color="black", alpha=0.7, label="Reale")
plt.bar(np.array(time_axis), pred_precip_ridge[-plot_days:], width=0.2, color="red", alpha=0.7, label="Predizione Ridge")
plt.bar(np.array(time_axis) + 0.2, pred_precip_lstm[-plot_days:], width=0.2, color="green", alpha=0.7, label="Predizione SpatioTemp CNN-GRU")
plt.title(f"Confronto Precipitazioni (Lead-Time: +{lead_time_plot+1} sett.) - Cella (Lat: {lat_val:.2f}, Lon: {lon_val:.2f})")
plt.xlabel("Settimana (Indice Relativo)")
plt.ylabel("Precipitazioni (mm)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# --- CELL INDEX 27 ---
# 8. Funzione per predire l'intero orizzonte futuro partendo dall'ultimo timestep noto
def forecast_horizon_lstm(model, scaler, last_sequence):
    model.eval()
    seq_batch = np.expand_dims(last_sequence, axis=0)
    n_feats = seq_batch.shape[-1]
    seq_batch_flat = seq_batch.reshape(-1, n_feats)
    seq_scaled_flat = scaler.transform(seq_batch_flat)
    seq_scaled_5d = seq_scaled_flat.reshape(seq_batch.shape)
    
    with torch.no_grad():
        inputs = torch.tensor(seq_scaled_5d, dtype=torch.float32).to(device)
        predictions = model(inputs).cpu().numpy()
    return predictions[0]

last_sequence = test_data[-look_back:, :, :, :]
predictions_future = forecast_horizon_lstm(model, scaler, last_sequence)

print(f"\n=== PREDIZIONE METEO PER LE PROSSIME {FORECAST_HORIZON} SETTIMANE (CNN-GRU) ===")
for day in range(min(3, FORECAST_HORIZON)):
    lat_val = lats[0]
    lon_val = lons[0]
    print(f"Settimana +{day+1}:")
    print(f"  Cella 0 (Lat: {lat_val:.2f}, Lon: {lon_val:.2f}) -> Temp: {predictions_future[day, 0, 0, 0]:.2f} °C | Precip: {predictions_future[day, 0, 0, 1]:.2f} mm")

# --- CELL INDEX 29 ---
# 6. Radar Meteo Spaziale - Animazione Dinamica (Generazione GIF / Player HTML5)
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
import sys

def create_radar_animation(day_idx=0, save_gif=True):
    # day_idx: campione del test set da visualizzare
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    
    # Rileviamo i limiti di temperatura globale per questo specifico giorno in modo da mantenere la scala fissa
    temp_actual_day = y_test[day_idx, :, :, :, 0]
    temp_pred_day = y_pred_lstm[day_idx, :, :, :, 0]
    vmin = min(temp_actual_day.min(), temp_pred_day.min())
    vmax = max(temp_actual_day.max(), temp_pred_day.max())
    
    # Prepariamo gli elementi della griglia geografica
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    
    def update(lead_time):
        for ax in axes:
            ax.clear()
            
        actual_grid = y_test[day_idx, lead_time, :, :, 0]
        pred_grid = y_pred_lstm[day_idx, lead_time, :, :, 0]
        error_grid = np.abs(actual_grid - pred_grid)
        
        # 1. Mappa Reale (ERA5)
        contour_act = axes[0].contourf(lons, lats, actual_grid, levels=100, cmap='coolwarm', vmin=vmin, vmax=vmax)
        axes[0].set_title(f"Temperatura Reale\n(Lead Time: +{lead_time+1} sett.)", fontsize=11, weight='bold')
        axes[0].set_xlabel("Longitudine")
        axes[0].set_ylabel("Latitudine")
        
        # 2. Predizione Spazio-Temporale CNN-GRU
        contour_pred = axes[1].contourf(lons, lats, pred_grid, levels=100, cmap='coolwarm', vmin=vmin, vmax=vmax)
        axes[1].set_title(f"Predizione CNN-GRU\n(Lead Time: +{lead_time+1} sett.)", fontsize=11, weight='bold')
        axes[1].set_xlabel("Longitudine")
        
        # 3. Mappa Errore Assoluto
        contour_err = axes[2].contourf(lons, lats, error_grid, levels=100, cmap='Oranges', vmin=0, vmax=max(5, error_grid.max()))
        axes[2].set_title(f"Errore Assoluto\n(|Reale - Pred|)", fontsize=11, weight='bold')
        axes[2].set_xlabel("Longitudine")
        
        for ax in axes:
            ax.scatter(lon_grid, lat_grid, color='black', alpha=0.15, s=10)
            ax.grid(True, linestyle='--', alpha=0.5)
            
        plt.suptitle(f"Radar Meteo Dinamico - Evoluzione Orizzonte Futuro (Campione Test #{day_idx})", fontsize=14, weight='bold', y=1.02)
        plt.tight_layout()

    # Generiamo l'animazione (1 frame per ogni giorno del forecast horizon)
    anim = FuncAnimation(fig, update, frames=FORECAST_HORIZON, interval=500, repeat=True)
    
    if save_gif:
        gif_filename = f"radar_forecast_day_{day_idx}_v2.gif"
        print(f"Salvataggio dell'animazione in: {gif_filename}...")
        try:
            anim.save(gif_filename, writer='pillow', fps=2)
            print("GIF salvata con successo!")
        except Exception as e:
            print(f"Impossibile salvare la GIF: {e}. Assicurati che la libreria 'pillow' sia installata.")
            
    plt.close(fig)
    return anim

# Creiamo l'animazione per il primo giorno del test set
anim = create_radar_animation(day_idx=0, save_gif=True)

# Se siamo in un ambiente interattivo (notebook), visualizziamo il player multimediale
if 'ipykernel' in sys.modules:
    try:
        from IPython.display import display
        display(HTML(anim.to_jshtml()))
    except Exception as e:
        print("Impossibile visualizzare il player HTML5 nel notebook:", e)



# --- CELL INDEX 31 ---
# 9. Analisi Spettrale delle Previsioni (Spatial Power Spectrum - Stile GenCast)
# Questa analisi replica il test di realismo fisico presentato nel paper GenCast (Fig. 2g/2m),
# verificando se le previsioni mantengono l'energia spettrale alle alte frequenze (dettagli spaziali).
import numpy as np

def compute_radial_power_spectrum(grid_data):
    """
    Calcola lo spettro di potenza radiale medio di un campo 2D usando la FFT.
    """
    # Rimuoviamo la media per focalizzarci sulle variazioni spaziali
    grid_centered = grid_data - np.mean(grid_data)
    f = np.fft.fft2(grid_centered)
    fshift = np.fft.fftshift(f)
    power_spectrum = np.abs(fshift)**2
    
    h, w = grid_data.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[-cy:h-cy, -cx:w-cx]
    r = np.sqrt(x**2 + y**2)
    
    r_int = np.round(r).astype(int)
    tbin = np.bincount(r_int.ravel(), power_spectrum.ravel())
    nr = np.bincount(r_int.ravel())
    radial_profile = tbin / np.maximum(nr, 1)
    return radial_profile

# Calcoliamo lo spettro medio nel test set per la Temperatura a un lead time specifico (es: +2 settimane e +4 settimane)
def plot_spectral_comparison(lead_times=[1, 3]): # Indici 1 (settimana 2) e 3 (settimana 4)
    plt.figure(figsize=(14, 6))
    
    for idx, lt in enumerate(lead_times):
        plt.subplot(1, len(lead_times), idx + 1)
        
        spectra_actual = []
        spectra_ridge = []
        spectra_lstm = []
        
        # Consideriamo un sottoinsieme di campioni per velocizzare il calcolo
        n_samples_spec = min(50, len(y_test))
        for t in range(n_samples_spec):
            # Temperatura (indice target 0)
            spec_act = compute_radial_power_spectrum(y_test[t, lt, :, :, 0])
            spec_rdg = compute_radial_power_spectrum(y_pred_ridge[t, lt, :, :, 0])
            spec_lst = compute_radial_power_spectrum(y_pred_lstm[t, lt, :, :, 0])
            
            spectra_actual.append(spec_act)
            spectra_ridge.append(spec_rdg)
            spectra_lstm.append(spec_lst)
            
        mean_spec_act = np.mean(spectra_actual, axis=0)
        mean_spec_rdg = np.mean(spectra_ridge, axis=0)
        mean_spec_lst = np.mean(spectra_lstm, axis=0)
        
        freqs = np.arange(len(mean_spec_act))
        
        # Plottiamo le curve dello spettro di potenza spaziale
        plt.loglog(freqs[1:], mean_spec_act[1:], 'k-', label='Reale (ERA5)', linewidth=2)
        plt.loglog(freqs[1:], mean_spec_rdg[1:], 'r--', label='Ridge Baseline', linewidth=1.5)
        plt.loglog(freqs[1:], mean_spec_lst[1:], 'g-.-', label='SpatioTemp ConvGRU V2 (Res)', linewidth=1.5)
        
        plt.title(f"Spettro di Potenza Spaziale (Lead Time: +{lt+1} sett.)")
        plt.xlabel("Frequenza Spaziale (Wavenumber)")
        plt.ylabel("Potenza Spettrale (Log)")
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.5)
        
    plt.suptitle("Analisi Realismo Spaziale (FFT) - Confronto con Metodologia GenCast", fontsize=14, weight='bold')
    plt.tight_layout()
    
    # Salviamo il plot
    spec_plot_filename = "confronto_spettrale_forecast_v2.png"
    plt.savefig(spec_plot_filename, dpi=150)
    print(f"Grafico dell'analisi spettrale salvato in: {spec_plot_filename}")
    plt.show()

# Eseguiamo l'analisi spettrale
plot_spectral_comparison()
