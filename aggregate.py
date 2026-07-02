import os
import sys
import glob
import zipfile
import xarray as xr
import pandas as pd
import numpy as np

DATA_DIR = "./data"

def preprocess_ds(ds):
    """
    Pre-process each semester dataset during loading to ensure
    consistent coordinate and variable naming.
    """
    rename_dict = {}
    if "valid_time" in ds.coords:
        rename_dict["valid_time"] = "time"
    if "latitude" in ds.coords:
        rename_dict["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename_dict["longitude"] = "lon"
        
    if rename_dict:
        ds = ds.rename(rename_dict)
        
    # Drop auxiliary expver/number variables that might interfere with aggregation
    for var in ["expver", "number"]:
        if var in ds.coords or var in ds.data_vars:
            ds = ds.drop_vars(var)
            
    return ds

def verify_and_fix_files(target_files):
    """
    Checks if any of the target semester files are actually zip archives,
    extracts them, and converts them to valid NetCDF files.
    """
    print("\n" + "=" * 60)
    print("VERIFICA E RIPRISTINO FILE FONTE (SEMESTRALI)")
    print("=" * 60)
    
    zip_files_to_fix = []
    
    for f in target_files:
        filename = os.path.basename(f)
        try:
            with open(f, "rb") as file:
                header = file.read(4)
                if header.startswith(b"PK\x03\x04"):
                    print(f"[-] {filename}: Rilevato archivio ZIP (ma ha estensione .nc)")
                    zip_files_to_fix.append(f)
                elif header.startswith(b"\x89HDF"):
                    print(f"[+] {filename}: File NetCDF reale (HDF5) valido")
                else:
                    print(f"[?] {filename}: Formato sconosciuto (header: {header})")
        except Exception as e:
            print(f"[Error] Impossibile leggere {filename}: {e}")
            
    if zip_files_to_fix:
        print(f"\nCi sono {len(zip_files_to_fix)} archivi ZIP da convertire...")
        for idx, f in enumerate(zip_files_to_fix, 1):
            filename = os.path.basename(f)
            print(f"\n[{idx}/{len(zip_files_to_fix)}] Elaborazione {filename}...")
            
            temp_dir = os.path.join(DATA_DIR, f"temp_extract_{idx}")
            os.makedirs(temp_dir, exist_ok=True)
            
            try:
                with zipfile.ZipFile(f, "r") as z:
                    z.extractall(temp_dir)
                    
                extracted = os.listdir(temp_dir)
                nc_extracted = [os.path.join(temp_dir, x) for x in extracted if x.endswith(".nc")]
                
                if not nc_extracted:
                    print(f"  [Errore] Nessun file .nc trovato all'interno di {filename}")
                    continue
                    
                instant_file = next((x for x in nc_extracted if "instant" in x), None)
                accum_file = next((x for x in nc_extracted if "accum" in x), None)
                
                if instant_file and accum_file:
                    print(f"  -> Rilevati file multipli (instant + accum). Fusione...")
                    ds_inst = xr.open_dataset(instant_file)
                    ds_acc = xr.open_dataset(accum_file)
                    
                    ds_inst.load()
                    ds_acc.load()
                    ds_inst.close()
                    ds_acc.close()
                    
                    ds_merged = xr.merge([ds_inst, ds_acc])
                    ds_merged = preprocess_ds(ds_merged)
                    
                    os.remove(f)
                    ds_merged.to_netcdf(f)
                    ds_merged.close()
                    print(f"  [OK] Creato NetCDF reale unito in {filename}")
                else:
                    print(f"  -> Trovato singolo file .nc. Sostituzione...")
                    single_file = nc_extracted[0]
                    ds_single = xr.open_dataset(single_file)
                    ds_single.load()
                    ds_single.close()
                    
                    ds_single = preprocess_ds(ds_single)
                    
                    os.remove(f)
                    ds_single.to_netcdf(f)
                    ds_single.close()
                    print(f"  [OK] Sostituito con NetCDF reale in {filename}")
                    
            except Exception as e:
                print(f"  [Errore] Fallito ripristino di {filename}: {e}")
            finally:
                import gc
                gc.collect()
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

def main():
    # 1. Parse Input Years and Options
    import argparse
    parser = argparse.ArgumentParser(description="Aggrega i dati meteo ERA5 per anni selezionati.")
    parser.add_argument("start_year", type=int, nargs="?", help="Anno di inizio")
    parser.add_argument("end_year", type=int, nargs="?", help="Anno di fine")
    parser.add_argument("--no-mean", action="store_true", help="Aggrega senza calcolare le medie giornaliere (risoluzione temporale originale)")
    args = parser.parse_args()

    if args.start_year is None or args.end_year is None:
        print("Parametri non forniti da riga di comando. Richiesta input interattivo:")
        try:
            start_year = int(input("Inserisci l'anno di inizio: "))
            end_year = int(input("Inserisci l'anno di fine: "))
            no_mean_input = input("Vuoi aggregare senza medie giornaliere (mantenendo la risoluzione originale)? (y/n) [Default: n]: ").strip().lower()
            no_mean = no_mean_input == 'y'
        except ValueError:
            print("Errore: inserire valori validi.")
            sys.exit(1)
    else:
        start_year = args.start_year
        end_year = args.end_year
        no_mean = args.no_mean

    if start_year > end_year:
        print("Errore: l'anno di inizio deve essere minore o uguale all'anno di fine.")
        sys.exit(1)

    print("=" * 60)
    if no_mean:
        print(f"AGGREGAZIONE ERA5 WEATHER (RISOLUZIONE ORIGINALE): {start_year} - {end_year}")
    else:
        print(f"AGGREGAZIONE ERA5 DAILY WEATHER (MEDIE/SOMME GIORNALIERE): {start_year} - {end_year}")
    print("=" * 60)

    # Determine target file name and path
    if no_mean:
        output_filename = f"era5_weather_{start_year}_{end_year}.nc"
    else:
        output_filename = f"era5_daily_weather_{start_year}_{end_year}.nc"
        
    output_path = os.path.join(DATA_DIR, output_filename)

    # Check if output file already exists
    if os.path.exists(output_path):
        print(f"\n[ATTENZIONE] Il file di output '{output_filename}' esiste già.")
        try:
            overwrite = input("Vuoi sovrascriverlo? (y/n): ").strip().lower()
            if overwrite != 'y':
                print("Operazione annullata. Il file esistente è stato conservato.")
                sys.exit(0)
        except (EOFError, KeyboardInterrupt):
            print("\nImpossibile leggere l'input. Operazione annullata.")
            sys.exit(1)

    # 2. Identify Target Files
    target_files = []
    missing_files = []
    for year in range(start_year, end_year + 1):
        for sem in [1, 2]:
            pattern = os.path.join(DATA_DIR, f"era5_{year}_sem{sem}.nc")
            found = glob.glob(pattern)
            if found:
                target_files.extend(found)
            else:
                missing_files.append(f"era5_{year}_sem{sem}.nc")

    if missing_files:
        print("\n[ATTENZIONE] Mancano i seguenti file semestrali attesi:")
        for mf in missing_files:
            print(f"  - {mf}")
        
        proceed = input("\nVuoi procedere comunque con i file presenti? (y/n): ").strip().lower()
        if proceed != 'y':
            print("Operazione annullata.")
            sys.exit(0)

    if not target_files:
        print("Errore: Nessun file semestrale trovato per il periodo indicato. Impossibile procedere.")
        sys.exit(1)

    # Sort files to ensure chronological order
    target_files = sorted(target_files)

    # 3. Verify and Fix Files if Zip
    verify_and_fix_files(target_files)

    # 4. Open, Resample, and Aggregate
    print("\n" + "=" * 60)
    if no_mean:
        print("AGGREGAZIONE DEI DATI (RISOLUZIONE ORIGINALE) IN CORSO...")
    else:
        print("AGGREGAZIONE DEI DATI GIORNALIERI IN CORSO...")
    print("=" * 60)

    try:
        # Open multifile dataset
        print(f"Caricamento di {len(target_files)} file...")
        ds = xr.open_mfdataset(target_files, combine="by_coords", preprocess=preprocess_ds)

        # Check required coordinates
        for coord in ["time", "lat", "lon"]:
            if coord not in ds.coords:
                raise ValueError(f"La coordinata '{coord}' è mancante dopo il caricamento.")

        if no_mean:
            # No resampling, use the dataset directly
            ds_daily = ds
        else:
            # Separate variables by resampling aggregation type
            mean_vars = ["t2m", "d2m", "u10", "v10", "sp", "msl", "tcc", "ssrd"]
            existing_mean_vars = [v for v in mean_vars if v in ds.data_vars]

            print("Calcolo delle medie giornaliere...")
            ds_mean = ds[existing_mean_vars].resample(time="1D").mean()

            if "tp" in ds.data_vars:
                print("Calcolo della precipitazione totale giornaliera...")
                ds_sum = ds[["tp"]].resample(time="1D").sum()
                ds_daily = xr.merge([ds_mean, ds_sum])
            else:
                ds_daily = ds_mean

            if "t2m" in ds.data_vars:
                # Tmax/Tmin giornaliere: necessarie per la definizione di ondata di calore
                # (nota: da dati 6-orari sono max/min di 4 campioni, non il vero estremo orario)
                print("Calcolo di Tmax/Tmin giornaliere...")
                ds_daily["t2m_max"] = ds["t2m"].resample(time="1D").max()
                ds_daily["t2m_min"] = ds["t2m"].resample(time="1D").min()

        # Build output dataset with conversions and rename to daily standard names
        print("Applicazione delle conversioni di unità...")
        data_vars = {}

        if "t2m" in ds_daily.data_vars:
            data_vars["temperature"] = (ds_daily["t2m"] - 273.15).astype("float32")
        if "t2m_max" in ds_daily.data_vars:
            data_vars["temperature_max"] = (ds_daily["t2m_max"] - 273.15).astype("float32")
        if "t2m_min" in ds_daily.data_vars:
            data_vars["temperature_min"] = (ds_daily["t2m_min"] - 273.15).astype("float32")
        if "tp" in ds_daily.data_vars:
            # Convert meters to mm
            data_vars["precipitation"] = (ds_daily["tp"] * 1000.0).astype("float32")
        if "d2m" in ds_daily.data_vars:
            data_vars["dewpoint"] = (ds_daily["d2m"] - 273.15).astype("float32")
        if "u10" in ds_daily.data_vars:
            data_vars["wind_u"] = ds_daily["u10"].astype("float32")
        if "v10" in ds_daily.data_vars:
            data_vars["wind_v"] = ds_daily["v10"].astype("float32")
        if "sp" in ds_daily.data_vars:
            # Convert Pa to hPa
            data_vars["pressure"] = (ds_daily["sp"] / 100.0).astype("float32")
        if "msl" in ds_daily.data_vars:
            # Convert Pa to hPa
            data_vars["msl"] = (ds_daily["msl"] / 100.0).astype("float32")
        if "ssrd" in ds_daily.data_vars:
            data_vars["ssrd"] = ds_daily["ssrd"].astype("float32")
        if "tcc" in ds_daily.data_vars:
            data_vars["tcc"] = ds_daily["tcc"].astype("float32")

        # Construct new Dataset
        ds_out = xr.Dataset(
            data_vars=data_vars,
            coords={
                "time": ds_daily["time"],
                "lat": ds_daily["lat"],
                "lon": ds_daily["lon"]
            }
        )

        # Clear variables attributes to match the target schema exactly
        ds_out.attrs = {}
        for var in ds_out.variables:
            ds_out[var].attrs = {}

        # Write to disk
        print(f"Scrittura del file NetCDF in corso: {output_path}...")
        ds_out.to_netcdf(output_path)

        ds_out.close()
        if not no_mean:
            ds_daily.close()
        ds.close()

        print("\n" + "=" * 60)
        print("VERIFICA DEL FILE PRODOTTO")
        print("=" * 60)

        # Open and print diagnostic information of the created file
        with xr.open_dataset(output_path) as ds_check:
            print(f"[OK] File {output_filename} salvato ed aperto con successo.")
            print(f"  Dimensioni: {dict(ds_check.sizes)}")
            print(f"  Variabili: {list(ds_check.data_vars)}")
            print(f"  Coordinate: {list(ds_check.coords)}")
            print(f"  Range temporale: {pd.to_datetime(ds_check.time.values.min())} -> {pd.to_datetime(ds_check.time.values.max())}")

        print("\n[SUCCESSO] Aggregazione completata!")

    except Exception as e:
        print(f"\n[FALLITO] L'aggregazione ha restituito un errore:\n{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
