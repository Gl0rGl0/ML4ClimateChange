import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

RESULTS_DIR = "./results_local"
FORECAST_HORIZON = 14

def main():
    # 1. Carica i file NumPy salvati
    if not os.path.exists(RESULTS_DIR):
        print(f"\n[ERRORE] La cartella '{RESULTS_DIR}' non esiste.")
        print("Assicurati di aver scaricato i file '.npy' generati dall'addestramento sulla VM.")
        sys.exit(1)

    print("Caricamento dei risultati in corso...")
    try:
        y_test = np.load(f"{RESULTS_DIR}/y_test.npy")
        y_pred_lstm = np.load(f"{RESULTS_DIR}/y_pred_lstm.npy")
        y_pred_ridge = np.load(f"{RESULTS_DIR}/y_pred_ridge.npy")
        predictions_future = np.load(f"{RESULTS_DIR}/predictions_future.npy")
        lats = np.load(f"{RESULTS_DIR}/lats.npy")
        lons = np.load(f"{RESULTS_DIR}/lons.npy")
    except FileNotFoundError as e:
        print(f"\n[ERRORE] File mancante in '{RESULTS_DIR}': {e.filename}")
        print("Assicurati di scaricare tutti i file '.npy' dalla VM.")
        sys.exit(1)

    n_samples = y_test.shape[0]
    n_lats, n_lons = len(lats), len(lons)
    print(f"Dati caricati correttamente!")
    print(f" - Numero campioni test set: {n_samples}")
    print(f" - Griglia spaziale: {n_lats}x{n_lons}")
    print(f" - Orizzonte temporale: {FORECAST_HORIZON} giorni")

    # 2. Calcolo Metriche (MAE, MSE) usando NumPy (senza dipendenza da scikit-learn)
    mae_temp = np.mean(np.abs(y_test[..., 0] - y_pred_ridge[..., 0]))
    mse_temp = np.mean((y_test[..., 0] - y_pred_ridge[..., 0]) ** 2)
    mae_temp_lstm = np.mean(np.abs(y_test[..., 0] - y_pred_lstm[..., 0]))
    mse_temp_lstm = np.mean((y_test[..., 0] - y_pred_lstm[..., 0]) ** 2)

    mae_precip = np.mean(np.abs(y_test[..., 1] - y_pred_ridge[..., 1]))
    mse_precip = np.mean((y_test[..., 1] - y_pred_ridge[..., 1]) ** 2)
    mae_precip_lstm = np.mean(np.abs(y_test[..., 1] - y_pred_lstm[..., 1]))
    mse_precip_lstm = np.mean((y_test[..., 1] - y_pred_lstm[..., 1]) ** 2)

    print("\n" + "=" * 60)
    print("=== CONFRONTO METRICHE SUL TEST SET (PREDIZIONE MULTI-HORIZON) ===")
    print("=" * 60)
    print(f"Temperatura (°C) (Media su orizzonte di {FORECAST_HORIZON} giorni):")
    print(f"  - Ridge Baseline    -> MAE: {mae_temp:.4f} °C | MSE: {mse_temp:.4f} °C²")
    print(f"  - SpatioTemp Model  -> MAE: {mae_temp_lstm:.4f} °C | MSE: {mse_temp_lstm:.4f} °C²")
    print(f"Precipitazioni (mm) (Media su orizzonte di {FORECAST_HORIZON} giorni):")
    print(f"  - Ridge Baseline    -> MAE: {mae_precip:.4f} mm | MSE: {mse_precip:.4f} mm²")
    print(f"  - SpatioTemp Model  -> MAE: {mae_precip_lstm:.4f} mm | MSE: {mse_precip_lstm:.4f} mm²")

    # 3. Plot delle Serie Storiche per una singola cella (Cella 0)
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
    plt.title(f"Confronto Temp (Lead-Time: +{lead_time_plot+1}d) - Cella (Lat: {lat_val:.2f}, Lon: {lon_val:.2f})")
    plt.ylabel("Temperatura (°C)")
    plt.legend()
    plt.grid(True)

    # Subplot Precipitazioni
    plt.subplot(2, 1, 2)
    plt.bar(np.array(time_axis) - 0.2, actual_precip[-plot_days:], width=0.2, color="black", alpha=0.7, label="Reale")
    plt.bar(np.array(time_axis), pred_precip_ridge[-plot_days:], width=0.2, color="red", alpha=0.7, label="Predizione Ridge")
    plt.bar(np.array(time_axis) + 0.2, pred_precip_lstm[-plot_days:], width=0.2, color="green", alpha=0.7, label="Predizione SpatioTemp CNN-GRU")
    plt.title(f"Confronto Precipitazioni (Lead-Time: +{lead_time_plot+1}d) - Cella (Lat: {lat_val:.2f}, Lon: {lon_val:.2f})")
    plt.xlabel("Giorno (Indice Relativo)")
    plt.ylabel("Precipitazioni (mm)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    print("\nVisualizzazione del plot delle serie storiche...")
    plt.show()

    # 4. Stampa future forecast
    print(f"\n=== PREDIZIONE METEO PER I PROSSIMI {FORECAST_HORIZON} GIORNI (CNN-GRU) ===")
    for day in range(min(3, FORECAST_HORIZON)):
        print(f"Giorno +{day+1}:")
        print(f"  Cella 0 (Lat: {lats[0]:.2f}, Lon: {lons[0]:.2f}) -> Temp: {predictions_future[day, 0, 0, 0]:.2f} °C | Precip: {predictions_future[day, 0, 0, 1]:.2f} mm")

    # 5. Generazione GIF Radar Meteo Spaziale
    print("\nGenerazione dell'animazione Radar Meteo...")
    create_radar_animation(y_test, y_pred_lstm, lats, lons, day_idx=0, save_gif=True)


def create_radar_animation(y_test, y_pred_lstm, lats, lons, day_idx=0, save_gif=True):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    
    # Range fisso di temperatura globale per quel giorno
    temp_actual_day = y_test[day_idx, :, :, :, 0]
    temp_pred_day = y_pred_lstm[day_idx, :, :, :, 0]
    vmin = min(temp_actual_day.min(), temp_pred_day.min())
    vmax = max(temp_actual_day.max(), temp_pred_day.max())
    
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    
    def update(lead_time):
        for ax in axes:
            ax.clear()
            
        actual_grid = y_test[day_idx, lead_time, :, :, 0]
        pred_grid = y_pred_lstm[day_idx, lead_time, :, :, 0]
        error_grid = np.abs(actual_grid - pred_grid)
        
        # 1. Mappa Reale
        axes[0].contourf(lons, lats, actual_grid, levels=100, cmap='coolwarm', vmin=vmin, vmax=vmax)
        axes[0].set_title(f"Temperatura Reale\n(Lead Time: +{lead_time+1}d)", fontsize=11, weight='bold')
        axes[0].set_xlabel("Longitudine")
        axes[0].set_ylabel("Latitudine")
        
        # 2. Predizione Spazio-Temporale CNN-GRU
        axes[1].contourf(lons, lats, pred_grid, levels=100, cmap='coolwarm', vmin=vmin, vmax=vmax)
        axes[1].set_title(f"Predizione CNN-GRU\n(Lead Time: +{lead_time+1}d)", fontsize=11, weight='bold')
        axes[1].set_xlabel("Longitudine")
        
        # 3. Mappa Errore Assoluto
        axes[2].contourf(lons, lats, error_grid, levels=100, cmap='Oranges', vmin=0, vmax=max(5, error_grid.max()))
        axes[2].set_title(f"Errore Assoluto\n(|Reale - Pred|)", fontsize=11, weight='bold')
        axes[2].set_xlabel("Longitudine")
        
        for ax in axes:
            ax.scatter(lon_grid, lat_grid, color='black', alpha=0.15, s=10)
            ax.grid(True, linestyle='--', alpha=0.5)
            
        plt.suptitle(f"Radar Meteo Dinamico - Evoluzione Orizzonte Futuro (Campione Test #{day_idx})", fontsize=14, weight='bold', y=1.02)
        plt.tight_layout()

    anim = FuncAnimation(fig, update, frames=FORECAST_HORIZON, interval=500, repeat=True)
    
    if save_gif:
        gif_filename = f"radar_forecast_day_{day_idx}.gif"
        print(f"Salvataggio dell'animazione in: {gif_filename}...")
        try:
            anim.save(gif_filename, writer='pillow', fps=2)
            print("GIF salvata con successo!")
        except Exception as e:
            print(f"Impossibile salvare la GIF: {e}. Assicurati che 'pillow' sia installata.")
            
    plt.close(fig)
    return anim

if __name__ == "__main__":
    main()
