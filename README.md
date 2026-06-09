# ML4ClimateChange — AI4WATER

**Early-warning di ondate di calore** per lo **stress idrico da caldo** nel bacino del Po,
costruito su dati climatici reali **ERA5 (Copernicus CDS)**. Le canicole fanno impennare la
domanda evapotraspirativa e irrigua: anticiparle supporta la gestione delle risorse idriche
(progetto AI4WATER, *Proposta 6 — Open Data Climatici*, con i modelli della *Proposta 3*).

| Notebook | Task | Modelli |
|---|---|---|
| [`early_warning.ipynb`](early_warning.ipynb) | Classificazione (ondate di calore) | LogReg / RF / SVM + **LSTM** |

## Early-warning ondate di calore

Classificazione di ondate di calore (tmax > **P90** del train per **≥ 3 giorni
consecutivi**) su griglia ERA5 5×5 nella pianura padana, con **previsione anticipata** a
orizzonte variabile (`LEAD`). Pipeline completa: EDA, feature engineering, **quattro
modelli** (LogReg / RF / SVM bilanciati + **LSTM**), **tuning** (`GridSearchCV` su
validation) e **calibrazione** delle probabilità (`CalibratedClassifierCV`), output
**operativo a 4 livelli** di allerta e mappe spaziali.

### Risultati (test 2022-2023, validati contro i baseline)

Le metriche assolute valgono solo se confrontate con riferimenti banali (**persistenza**
e **climatologia**): un early-warning ha senso solo se li batte.

| | F1@0.5 | ROC-AUC | PR-AUC | Brier Skill Score |
|---|---|---|---|---|
| **Modello (LogReg + Z500)** | **0.66** | **0.97** | **0.72** | **+0.42** vs climatologia |
| Persistenza (+3gg) | 0.61 | 0.79 | 0.41 | — |
| Climatologia | 0.20 | 0.78 | 0.29 | (riferimento) |
| No-skill (prevalenza) | — | 0.50 | 0.10 | — |

- **Sul ranking e sulla probabilità il modello domina i baseline**: PR-AUC 0.72 vs 0.41
  (persistenza) / 0.29 (climatologia), e **Brier Skill Score +0.42** → le probabilità
  calibrate sono nettamente migliori della climatologia.
- Il predittore **causale Z500** (blocco anticiclonico) porta l'uplift di F1 sulla persistenza
  a +3gg da +0.03 a **+0.05** (PR-AUC 0.67 → 0.72, BSS +0.36 → +0.42).
- Il tuning recupera il Random Forest (F1 **0.08 → 0.59**); la LSTM è competitiva.
- **Recall ~0.91** sul test 2022-2023 (la mega-ondata estate 2022 è ben individuata).

### Il risultato chiave: skill che cresce con l'orizzonte

A corto raggio la persistenza meteorologica è fortissima; il **valore aggiunto del modello
cresce con il lead-time** — ed è lì che un early-warning serve davvero (più tempo per agire):

| Lead | F1 modello | F1 persistenza | Uplift |
|---|---|---|---|
| +1 gg | 0.83 | 0.85 | ~0 |
| +3 gg | 0.66 | 0.61 | **+0.05** |
| +5 gg | 0.61 | 0.50 | **+0.10** |
| +7 gg | 0.56 | 0.45 | **+0.10** |
| +10 gg | 0.49 | 0.37 | **+0.12** |

![skill vs lead-time](images/early_warning/leadtime_sweep.png)

Lo scarto è generato da **feature fisiche** mirate: anomalia climatica (`tmax/tmean −
clima(giorno)`, *quanto* fa caldo rispetto al normale), *heat margin* (`tmax − soglia`) e
soprattutto l'**anomalia di Z500** — il geopotenziale a 500 hPa, firma del **blocco
anticiclonico** che *causa* l'ondata giorni prima (la causa, non il sintomo termico). Z500 alza
**PR-AUC 0.67 → 0.72** e **BSS +0.36 → +0.43** (ablation in [`REVIEW.md`](REVIEW.md)). Candidati
testati e **scartati con misure** perché ridondanti: l'umidità a 2 m (`tmean − dewpoint`) e
l'**umidità del suolo** (`swvl1`) — entrambe neutre/negative, il segnale è già in z500.

## Dati

ERA5, scaricati con **`download_era5_enriched.py`**: temperatura tmax/tmin/tmean, **dewpoint** e
**Z500** (geopotenziale a 500 hPa, da `derived-era5-pressure-levels`) → `data/era5_daily_enriched_2018_2023.nc`.
L'**umidità del suolo** (`swvl1`) si scarica con **`download_swvl1_arco.py`** da **ARCO-ERA5**
(Google Cloud, accesso anonimo) — utile quando il servizio CDS single-levels è *down*. Il dataset
arricchito è **versionato** per riproducibilità: il notebook gira out-of-the-box senza account CDS.
Se mancasse, viene generato un **fallback sintetico** dimostrativo (metriche prive di significato fisico).

## Come eseguire

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas xarray netCDF4 scikit-learn torch matplotlib ipywidgets
pip install gcsfs zarr dask   # solo per download_swvl1_arco.py (ARCO-ERA5 su Google Cloud)
jupyter lab            # apri early_warning.ipynb
python honest_eval.py  # rigenera la review (ablation, CV spaziale, metriche calibrate, reliability)
```

## Note metodologiche

- **Split cronologici** (no shuffle): train 2018-20 / val 2021 / test 2022-23. Soglia P90 e
  scaler **fit solo sul train** → niente data leakage.
- **Lead-time ≥ 2** evita la sovrapposizione finestra/target: è vera previsione, non persistenza.
- **Validazione onesta**: ogni risultato è confrontato con persistenza e climatologia; per gli
  eventi rari si privilegiano **PR-AUC** e **Brier Skill Score** alla ROC-AUC (gonfiata dagli
  zeri invernali: ~0.96 su tutto l'anno, ~0.80 in sola estate).
- **Limiti dichiarati**: griglia 5×5 su 1°×1° → forte autocorrelazione spaziale (CI reali più
  larghi); distribution shift 2022 (prevalenza test ~2× il train). Dettagli e riproduzione in
  [`REVIEW.md`](REVIEW.md).
