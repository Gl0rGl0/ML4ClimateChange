import os
import glob
import zipfile
import xarray as xr
import pandas as pd

DATA_DIR = "./data"

def verify_and_fix():
    print("=" * 60)
    print("DIAGNOSTICA E RIPRISTINO DATASET ERA5")
    print("=" * 60)
    
    # Trova tutti i file .nc nella cartella data/
    nc_files = glob.glob(os.path.join(DATA_DIR, "*.nc"))
    if not nc_files:
        print(f"Nessun file .nc trovato in {DATA_DIR}.")
        return
        
    print(f"Trovati {len(nc_files)} file .nc complessivi.")
    
    zip_files_to_fix = []
    valid_nc_files = []
    
    for f in nc_files:
        filename = os.path.basename(f)
        try:
            with open(f, "rb") as file:
                header = file.read(4)
                if header.startswith(b"PK\x03\x04"):
                    print(f"[-] {filename}: Rilevato archivio ZIP (ma ha estensione .nc)")
                    zip_files_to_fix.append(f)
                elif header.startswith(b"\x89HDF"):
                    print(f"[+] {filename}: File NetCDF reale (HDF5) valido")
                    valid_nc_files.append(f)
                else:
                    print(f"[?] {filename}: Formato sconosciuto (header: {header})")
        except Exception as e:
            print(f"[Error] Impossibile leggere {filename}: {e}")
            
    if zip_files_to_fix:
        print("\n" + "=" * 60)
        print("CONVERSIONE ARCHIVI ZIP IN NETCDF REALI")
        print("=" * 60)
        print(f"Ci sono {len(zip_files_to_fix)} archivi ZIP da scompattare e convertire...")
        
        for idx, f in enumerate(zip_files_to_fix, 1):
            filename = os.path.basename(f)
            print(f"\n[{idx}/{len(zip_files_to_fix)}] Elaborazione {filename}...")
            
            # Crea una directory temporanea univoca per questa iterazione per evitare conflitti di file lock
            temp_dir = os.path.join(DATA_DIR, f"temp_extract_{idx}")
            os.makedirs(temp_dir, exist_ok=True)
            
            try:
                # Estrai l'archivio ZIP
                with zipfile.ZipFile(f, "r") as z:
                    z.extractall(temp_dir)
                    
                extracted = os.listdir(temp_dir)
                
                # Trova i file NetCDF estratti
                nc_extracted = [os.path.join(temp_dir, x) for x in extracted if x.endswith(".nc")]
                
                if not nc_extracted:
                    print(f"  [Errore] Nessun file .nc trovato all'interno di {filename}")
                    continue
                    
                # Se ci sono sia file 'instant' che 'accum', fondili
                instant_file = next((x for x in nc_extracted if "instant" in x), None)
                accum_file = next((x for x in nc_extracted if "accum" in x), None)
                
                if instant_file and accum_file:
                    print(f"  -> Rilevati file multipli (instant + accum). Fusione con xarray...")
                    ds_inst = xr.open_dataset(instant_file)
                    ds_acc = xr.open_dataset(accum_file)
                    
                    # Carica i dati in memoria per consentire la rimozione/chiusura dei file su disco (per Windows)
                    ds_inst.load()
                    ds_acc.load()
                    
                    ds_inst.close()
                    ds_acc.close()
                    
                    # Merge dei due dataset caricati in memoria
                    ds_merged = xr.merge([ds_inst, ds_acc])
                    
                    # Rinomina la coordinata temporale se necessario (es: valid_time -> time)
                    rename_dict = {}
                    if "valid_time" in ds_merged.coords:
                        rename_dict["valid_time"] = "time"
                    if "latitude" in ds_merged.coords:
                        rename_dict["latitude"] = "lat"
                    if "longitude" in ds_merged.coords:
                        rename_dict["longitude"] = "lon"
                    
                    if rename_dict:
                        ds_merged = ds_merged.rename(rename_dict)
                        print(f"  -> Rinominate coordinate: {rename_dict}")
                    
                    # Elimina variabili non necessarie per evitare conflitti o spreco di spazio
                    for var_to_drop in ["expver", "number"]:
                        if var_to_drop in ds_merged.coords or var_to_drop in ds_merged.data_vars:
                            ds_merged = ds_merged.drop_vars(var_to_drop)
                    
                    # Rimuovi il file zip originale prima di salvare il NetCDF reale
                    os.remove(f)
                    
                    # Salva il file come NetCDF reale
                    ds_merged.to_netcdf(f)
                    ds_merged.close()
                    print(f"  [OK] Creato NetCDF reale unito in {filename}")
                else:
                    # Se c'è solo un file, sostituisci il file originale con quello estratto
                    print(f"  -> Trovato singolo file .nc. Sostituzione...")
                    single_file = nc_extracted[0]
                    
                    # Carica e rinomina le coordinate se necessario
                    ds_single = xr.open_dataset(single_file)
                    ds_single.load()
                    ds_single.close()
                    
                    rename_dict = {}
                    if "valid_time" in ds_single.coords:
                        rename_dict["valid_time"] = "time"
                    if "latitude" in ds_single.coords:
                        rename_dict["latitude"] = "lat"
                    if "longitude" in ds_single.coords:
                        rename_dict["longitude"] = "lon"
                        
                    if rename_dict:
                        ds_single = ds_single.rename(rename_dict)
                    
                    # Elimina expver e number
                    for var_to_drop in ["expver", "number"]:
                        if var_to_drop in ds_single.coords or var_to_drop in ds_single.data_vars:
                            ds_single = ds_single.drop_vars(var_to_drop)
                            
                    # Rimuovi zip e scrivi netcdf
                    os.remove(f)
                    ds_single.to_netcdf(f)
                    ds_single.close()
                    print(f"  [OK] Sostituito con NetCDF reale in {filename}")
                    
            except Exception as e:
                import traceback
                print(f"  [Errore] Fallito ripristino di {filename}: {e}")
                traceback.print_exc()
            finally:
                # Forza il garbage collection per rilasciare eventuali lock rimasti di xarray/netcdf4
                import gc
                gc.collect()
                # Pulisci cartella temporanea
                if os.path.exists(temp_dir):
                    for x in os.listdir(temp_dir):
                        try:
                            os.remove(os.path.join(temp_dir, x))
                        except Exception:
                            pass
                    try:
                        os.rmdir(temp_dir)
                    except Exception:
                        pass
            
        print("\nConversione completata.")
    else:
        print("\nNessun archivio ZIP da convertire.")

    print("\n" + "=" * 60)
    print("VERIFICA AGGREGAZIONE (open_mfdataset)")
    print("=" * 60)
    
    # 1. Prova ad aggregare i file semestrali (era5_*_sem*.nc)
    sem_pattern = os.path.join(DATA_DIR, "era5_*_sem*.nc")
    sem_files = sorted(glob.glob(sem_pattern))
    
    if not sem_files:
        print("Nessun file semestrale (era5_*_sem*.nc) trovato per testare l'aggregazione.")
    else:
        print(f"Tentativo di aggregare {len(sem_files)} file semestrali (era5_*_sem*.nc)...")
        try:
            ds_raw = xr.open_mfdataset(sem_pattern, combine="by_coords")
            print("\n[SUCCESSO] Aggregazione file semestrali completata con successo!")
            print(f"  Dimensioni dataset: {dict(ds_raw.sizes)}")
            print(f"  Variabili incluse: {list(ds_raw.data_vars)}")
            print(f"  Coordinate: {list(ds_raw.coords)}")
            print(f"  Range temporale: {pd.to_datetime(ds_raw.time.values.min())} -> {pd.to_datetime(ds_raw.time.values.max())}")
            ds_raw.close()
        except Exception as e:
            print(f"\n[FALLITO] L'aggregazione dei semestri ha restituito un errore:\n{type(e).__name__}: {e}")
            
    # 2. Verifica se era5_weather_data_v0.nc e' leggibile
    v0_path = os.path.join(DATA_DIR, "era5_weather_data_v0.nc")
    if os.path.exists(v0_path):
        print(f"\nVerifica di {os.path.basename(v0_path)}...")
        try:
            ds_v0 = xr.open_dataset(v0_path)
            print(f"  [OK] File leggibile. Dimensioni: {dict(ds_v0.sizes)}")
            print(f"  Variabili: {list(ds_v0.data_vars)}")
            ds_v0.close()
        except Exception as e:
            print(f"  [Errore] Impossibile leggere {os.path.basename(v0_path)}: {e}")

if __name__ == "__main__":
    verify_and_fix()
