import os
import time
import pandas as pd
import xarray as xr

# 1. Caricamento pigro (lazy) dei file semestrali
print("Caricamento dei file semestrali con Dask...")
ds_raw = xr.open_mfdataset("./data/era5_*_sem*.nc", combine="by_coords")

# 2. Aggregazione a livello giornaliero (sempre lazily con Dask)
print("Definizione delle operazioni di aggregazione giornaliera (lazy)...")
temp_daily = ds_raw["t2m"].resample(time="D").mean() - 273.15
precip_daily = (ds_raw["tp"] * 1000.0).resample(time="D").sum()
dew_daily = ds_raw["d2m"].resample(time="D").mean() - 273.15
wind_u_daily = ds_raw["u10"].resample(time="D").mean()
wind_v_daily = ds_raw["v10"].resample(time="D").mean()
press_daily = (ds_raw["sp"] / 100.0).resample(time="D").mean()
msl_daily = (ds_raw["msl"] / 100.0).resample(time="D").mean()
ssrd_daily = ds_raw["ssrd"].resample(time="D").mean()
tcc_daily = ds_raw["tcc"].resample(time="D").mean()

# Costruiamo il dataset mantenendo la natura Lazy di Dask (senza .values)
ds_daily = xr.Dataset(
    data_vars={
        "temperature": temp_daily,
        "precipitation": precip_daily,
        "dewpoint": dew_daily,
        "wind_u": wind_u_daily,
        "wind_v": wind_v_daily,
        "pressure": press_daily,
        "msl": msl_daily,
        "ssrd": ssrd_daily,
        "tcc": tcc_daily,
    }
)

# 3. Salvataggio in un unico file NetCDF (Consigliato per Xarray/Geospaziale)
# Questa operazione calcola ed esegue il salvataggio effettivo
out_nc = "./data/era5_daily_weather_2015_2025.nc"
if not os.path.exists(out_nc):
    print(f"\nSalvataggio del dataset giornaliero aggregato in: {out_nc}...")
    start_time = time.time()
    # Scrittura su disco di tutte le operazioni pianificate
    ds_daily.to_netcdf(out_nc)
    print(f"Salvataggio completato in {time.time() - start_time:.2f} secondi!")
else:
    print(f"\nIl file NetCDF {out_nc} è già presente.")

# 4. Lettura del file salvato (istantanea!)
print("\nTentativo di riaprire il file NetCDF salvato...")
start_time = time.time()
ds_loaded = xr.open_dataset(out_nc)
print(f"File NetCDF caricato in {time.time() - start_time:.4f} secondi!")
print(ds_loaded)

# 5. Opzione "Mega Tabella" (DataFrame Pandas salvato in Parquet)
# Utile se preferisci lavorare direttamente in formato tabulare bidimensionale
out_parquet = "./data/era5_daily_weather_2015_2025.parquet"
try:
    print(f"\nConversione in DataFrame per esportazione Parquet...")
    start_time = time.time()
    df = ds_loaded.to_dataframe().reset_index()
    print(f"Conversione in DataFrame completata in {time.time() - start_time:.2f} secondi!")
    
    if not os.path.exists(out_parquet):
        print(f"Salvataggio in Parquet: {out_parquet}...")
        start_time = time.time()
        df.to_parquet(out_parquet)
        print(f"Esportazione Parquet completata in {time.time() - start_time:.2f} secondi!")
    else:
        print(f"Il file Parquet {out_parquet} è già presente.")

    # 6. Lettura del file Parquet (super veloce!)
    print("\nTentativo di riaprire la mega-tabella Parquet con Pandas...")
    start_time = time.time()
    df_loaded = pd.read_parquet(out_parquet)
    print(f"Mega-tabella Parquet caricata in {time.time() - start_time:.4f} secondi!")
    print(f"Dimensioni tabella: {df_loaded.shape} (righe x colonne)")
    print(df_loaded.head())
    
except ImportError as e:
    print("\n" + "!" * 60)
    print("ATTENZIONE: Esportazione in formato Parquet fallita.")
    print("Motivo: pyarrow o fastparquet non sono installati sul sistema.")
    print("Puoi installarli eseguendo nel terminale:")
    print("    pip install pyarrow")
    print("Nel frattempo, puoi comunque usare il file NetCDF (.nc) che è stato salvato con successo!")
    print("!" * 60)
except Exception as e:
    print(f"\nErrore durante la conversione/esportazione in DataFrame: {e}")