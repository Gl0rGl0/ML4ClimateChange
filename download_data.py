import os
import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description="Scarica i dati semestrali ERA5 Copernicus.")
    parser.add_argument("start_year", type=int, help="Anno di inizio del download (es. 2015)")
    parser.add_argument("end_year", type=int, help="Anno di fine del download (es. 2025)")
    parser.add_argument("--data-dir", type=str, default="./data", help="Cartella in cui salvare i dati scaricati")
    args = parser.parse_args()

    start_year = args.start_year
    end_year = args.end_year
    data_dir = args.data_dir

    if start_year > end_year:
        print("Errore: l'anno di inizio deve essere minore o uguale all'anno di fine.")
        sys.exit(1)

    os.makedirs(data_dir, exist_ok=True)

    years = [str(y) for y in range(start_year, end_year + 1)]
    semesters = [
        {"name": "sem1", "months": ["01", "02", "03", "04", "05", "06"]},
        {"name": "sem2", "months": ["07", "08", "09", "10", "11", "12"]}
    ]

    print("=" * 60)
    print(f"DOWNLOAD DATI ERA5 COPERNICUS: {start_year} - {end_year}")
    print("=" * 60)

    try:
        from ecmwf.datastores import Client
    except ImportError:
        print("Errore: La libreria 'ecmwf.datastores' non è installata.")
        print("Installa la libreria tramite pip o assicurati di essere nell'ambiente corretto.")
        sys.exit(1)

    try:
        client = Client()
        collection_id = "reanalysis-era5-single-levels"
        
        print(f"Inizio download sequenziale a blocchi di 6 mesi ({len(years)} anni totali)...")
        
        for year in years:
            for sem in semesters:
                target_file = f"{data_dir}/era5_{year}_{sem['name']}.nc"
                if os.path.exists(target_file):
                    print(f"  -> File {os.path.basename(target_file)} già scaricato. Salto.")
                    continue
                print(f"\n-> Scaricamento {year} - {sem['name'].upper()} (Scala Europea)...")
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
                print(f"   [OK] Blocco {year} - {sem['name'].upper()} completato!")
        
        print("\n[SUCCESSO] Tutti i download richiesti sono stati completati.")

    except Exception as e:
        print(f"\n[ERRORE] Il download è fallito: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
