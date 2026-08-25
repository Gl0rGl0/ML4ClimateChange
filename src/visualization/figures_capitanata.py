"""Figure del paper generate dai dati, non trascritte a mano.

Ogni figura prodotta qui si ricava dal solo NetCDF della Capitanata e dalle
etichette: nessun numero e' scritto nel codice, quindi rigenerando lo script
le figure restano allineate ai dati. Non serve addestrare modelli.

Uso:
    python figures_capitanata.py --data data/era5land_capitanata_1950_2024.nc
"""
import sys
import argparse
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.data.labels import doy_percentile_climatology, hot_days, heatwave_mask
except ModuleNotFoundError:
    from labels import doy_percentile_climatology, hot_days, heatwave_mask

OUT = "results/figures/early_warning"
TRAIN_END, VAL_END = 2010, 2017


def carica(path):
    ds = xr.open_dataset(path)
    ren = {}
    if "valid_time" in ds.coords: ren["valid_time"] = "time"
    if "latitude" in ds.coords:   ren["latitude"] = "lat"
    if "longitude" in ds.coords:  ren["longitude"] = "lon"
    ds = ds.rename(ren)
    ds["tmax"] = ds["tmax"] - 273.15
    return ds


def etichette(ds):
    """Le due definizioni di ondata di calore, entrambe con soglie dal solo train."""
    tmax = ds["tmax"]
    clim = doy_percentile_climatology(tmax, slice(None, str(TRAIN_END)))
    pa = heatwave_mask(hot_days(tmax, clim)).values

    t2 = tmax.values.reshape(tmax.shape[0], -1)
    n_train = int((tmax.indexes["time"].year.values <= TRAIN_END).sum())
    thr = np.percentile(t2[:n_train], 90, axis=0)
    hot = t2 > thr
    flat = np.zeros_like(hot, dtype=bool)
    flat[2:] = hot[2:] & hot[1:-1] & hot[:-2]
    return pa.reshape(pa.shape[0], -1), flat


def fig_dominio(ds, land, nome):
    """Le celle di terra effettivamente usate, colorate dalla Tmax media estiva."""
    estate = ds["tmax"].sel(time=ds["time"].dt.season == "JJA").mean("time")
    fig, ax = plt.subplots(figsize=(6.5, 5.6), dpi=200)
    m = ax.pcolormesh(ds["lon"], ds["lat"], estate, cmap="YlOrRd", shading="auto")
    ax.plot(15.55, 41.46, "k*", markersize=14, markeredgewidth=0.6,
            markerfacecolor="white", label="Foggia")
    ax.set_xlabel("Longitudine (°E)"); ax.set_ylabel("Latitudine (°N)")
    ax.set_title(f"Dominio di analisi: {land.sum()} celle di terra su {land.size}\n"
                 f"($T_{{max}}$ media estiva 1950–2024, griglia ERA5-Land 0.1°)", fontsize=10)
    ax.set_aspect("equal"); ax.legend(loc="lower left", fontsize=8)
    fig.colorbar(m, ax=ax, label="°C").ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/{nome}", bbox_inches="tight"); plt.close(fig)


def fig_stagionalita(times, pa, flat, land, nome):
    """Dove cadono i positivi nell'anno: e' qui che le due label divergono."""
    mesi = times.month.values
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    x = np.arange(1, 13); w = 0.38
    for i, (lab, hw, col) in enumerate([("Perkins & Alexander", pa, "#1f77b4"),
                                        ("P90 piatto", flat, "#d62728")]):
        tot = hw[:, land].sum()
        quote = [hw[mesi == m][:, land].sum() / tot * 100 for m in x]
        ax.bar(x + (i - 0.5) * w, quote, w, label=lab, color=col, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(["G", "F", "M", "A", "M", "G", "L", "A", "S", "O", "N", "D"])
    ax.set_ylabel("% dei giorni-cella positivi")
    ax.set_title("Distribuzione stagionale degli eventi secondo le due definizioni di target",
                 fontsize=10)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{nome}", bbox_inches="tight"); plt.close(fig)


def fig_shift(times, pa, land, nome):
    """La prevalenza cresce perche' la soglia resta ferma sul clima del passato."""
    anni = times.year.values
    uniq = np.unique(anni)
    prev = [pa[anni == a][:, land].mean() for a in uniq]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    ax.plot(uniq, prev, color="#1f77b4", linewidth=1.2)
    ax.axvspan(uniq[0], TRAIN_END, color="#cccccc", alpha=0.45)
    ax.axvspan(TRAIN_END, VAL_END, color="#aaaaaa", alpha=0.35)
    ax.axvspan(VAL_END, uniq[-1], color="#ffb37a", alpha=0.35)
    for x0, x1, txt in [(uniq[0], TRAIN_END, "train"), (TRAIN_END, VAL_END, "val"),
                        (VAL_END, uniq[-1], "test")]:
        ax.text((x0 + x1) / 2, max(prev) * 0.95, txt, ha="center", fontsize=9)
    ax.set_xlabel("Anno"); ax.set_ylabel("prevalenza del target")
    ax.set_title("Prevalenza annuale del target Perkins & Alexander:\n"
                 "le soglie sono stimate sul 1950–2010 e il clima si sposta sotto di esse",
                 fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{nome}", bbox_inches="tight"); plt.close(fig)


def fig_trend(ds, nome):
    """Tmax annuale, media e assoluta, con la retta di tendenza."""
    tmax = ds["tmax"]
    med = tmax.mean(dim=["lat", "lon"]).groupby("time.year").mean()
    ass = tmax.max(dim=["lat", "lon"]).groupby("time.year").max()
    anni = med["year"].values
    b, a = np.polyfit(anni, med.values, 1)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
    ax.plot(anni, ass, color="#d62728", marker="o", markersize=2.5, linewidth=0.9,
            label="$T_{max}$ assoluta annuale")
    ax.plot(anni, med, color="#1f77b4", marker="s", markersize=2.5, linewidth=0.9,
            label="$T_{max}$ media annuale")
    ax.plot(anni, a + b * anni, "k--", linewidth=1.1,
            label=f"tendenza: {b*10:+.2f} °C / decennio")
    ax.set_xlabel("Anno"); ax.set_ylabel("Temperatura (°C)")
    ax.set_title("Evoluzione della temperatura massima sulla Capitanata, 1950–2024", fontsize=10)
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{nome}", bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5land_capitanata_1950_2024.nc")
    a = ap.parse_args()

    ds = carica(a.data)
    times = pd.to_datetime(ds["time"].values)
    pa, flat = etichette(ds)
    land = ~np.isnan(ds["tmax"].values.reshape(len(times), -1)).any(axis=0)

    for f, nome in [(lambda n: fig_dominio(ds, land, n), "fig_dominio.png"),
                    (lambda n: fig_stagionalita(times, pa, flat, land, n), "fig_stagionalita_target.png"),
                    (lambda n: fig_shift(times, pa, land, n), "fig_shift_prevalenza.png"),
                    (lambda n: fig_trend(ds, n), "fig_trend_75y.png")]:
        f(nome)
        print("scritta", f"{OUT}/{nome}", flush=True)


if __name__ == "__main__":
    main()
