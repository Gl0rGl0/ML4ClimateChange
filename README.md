# ML4ClimateChange — AI4WATER

![banner](images/banner.png)

Sistema di supporto decisionale per lo **stress idrico da caldo** nel bacino del Po,
costruito su dati climatici reali **ERA5 (Copernicus CDS)**. Un unico progetto, **due
moduli complementari**: dalla *previsione* del meteo all'*allerta* operativa.

| Modulo | Notebook | Task | Modelli |
|---|---|---|---|
| **A — Forecasting** | [`forecasting_meteorologico.ipynb`](forecasting_meteorologico.ipynb) | Regressione (temperatura & precipitazioni) | Ridge + **LSTM** (PyTorch) |
| **B — Early-warning** | [`early_warning.ipynb`](early_warning.ipynb) | Classificazione (ondate di calore) | LogReg / RF / SVM + **LSTM** |

> **Il ponte tra i due**: il **Modulo A** stima *quanto* farà caldo; il **Modulo B**
> traduce le condizioni in una **decisione** — un livello di allerta verde/giallo/
> arancione/rosso per le prossime 24h.

## Modulo B — Early-warning in azione

**Mappa spaziale dell'allerta** (griglia 5×5, slider interattivo nel notebook): tmax,
probabilità di canicola e livello di allerta; i cerchietti neri sono le canicole reali.

![mappa allerta](images/early_warning/heatwave_alert_map.png)

**Timeline dei livelli di allerta** (test 2022-2023) e **curva ROC** dei classificatori:

![livelli allerta](images/early_warning/heatwave_alert_levels.png)
![roc](images/early_warning/heatwave_roc_curve.png)

Confronto modelli (test 2022-2023): la **LSTM** massimizza il recall (≈0.96, cattura
quasi tutti gli eventi); i modelli scikit-learn sono più prudenti (precision alta).
La scala di allerta risulta ben calibrata: la quota di eventi reali cresce
da verde a rosso (0.00 → 0.44 → 0.80 → 0.90).

## Dati

ERA5 da Copernicus CDS, scaricati con gli script `download_era5*.py`
(`download_era5_daily.py`, `download_era5_enriched.py`). I `.nc` non sono versionati
(`.gitignore`): se mancano, i notebook generano un **fallback sintetico** dimostrativo.

## Come eseguire

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas xarray netCDF4 scikit-learn torch matplotlib ipywidgets
jupyter lab    # apri early_warning.ipynb o forecasting_meteorologico.ipynb
```

## Note metodologiche

- **Split cronologici** (no shuffle) e soglie tarate su **validation** → niente data leakage.
- Etichettatura canicola: tmax > **P90** (solo train) per **≥ 3 giorni consecutivi**.
- Limite dichiarato: la label sfrutta la **persistenza** (avviso a +1 giorno, non a lungo
  orizzonte); celle trattate come campioni indipendenti.
