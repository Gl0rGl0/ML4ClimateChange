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
| **Modello (LogReg/LSTM)** | **0.62–0.64** | **0.96** | **0.67** | **+0.36** vs climatologia |
| Persistenza (+3gg) | 0.61 | 0.79 | 0.41 | — |
| Climatologia | 0.20 | 0.78 | 0.29 | (riferimento) |
| No-skill (prevalenza) | — | 0.50 | 0.10 | — |

- **Sul ranking e sulla probabilità il modello domina i baseline**: PR-AUC 0.67 vs 0.41
  (persistenza) / 0.29 (climatologia), e **Brier Skill Score +0.36** → le probabilità
  calibrate sono nettamente migliori della climatologia.
- Il tuning recupera il Random Forest (F1 **0.08 → 0.58**); la LSTM è competitiva (F1 0.62).
- La scala di allerta è ben calibrata: la quota di eventi reali cresce da verde a rosso.
- L'**evento estate 2022** (siccità del Po) è ben individuato (recall ~0.88).

### Il risultato chiave: skill che cresce con l'orizzonte

A corto raggio la persistenza meteorologica è fortissima; il **valore aggiunto del modello
cresce con il lead-time** — ed è lì che un early-warning serve davvero (più tempo per agire):

| Lead | F1 modello | F1 persistenza | Uplift |
|---|---|---|---|
| +1 gg | 0.84 | 0.85 | ~0 |
| +3 gg | 0.64 | 0.61 | **+0.03** |
| +5 gg | 0.60 | 0.50 | **+0.09** |
| +7 gg | 0.57 | 0.45 | **+0.11** |
| +10 gg | 0.51 | 0.37 | **+0.14** |

![skill vs lead-time](images/early_warning/leadtime_sweep.png)

Lo scarto è generato da **feature fisiche** mirate: anomalia climatica (`tmax/tmean −
clima(giorno)`, *quanto* fa caldo rispetto al normale) e *heat margin* (`tmax − soglia`).
L'**umidità** (`tmean − dewpoint`), testata dopo aver scaricato il dewpoint, è risultata
neutra: il segnale è già nelle feature termiche (vedi ablation in [`REVIEW.md`](REVIEW.md)).

## Dati

ERA5 da Copernicus CDS, scaricati con **`download_era5_enriched.py`** (l'unico downloader del
progetto: tmax/tmin/tmean/**dewpoint** → `data/era5_daily_enriched_2018_2023.nc`). Il dataset
arricchito (550K, con dewpoint) è **versionato** per riproducibilità: il notebook gira
out-of-the-box senza account CDS. Se mancasse, viene generato un **fallback sintetico**
dimostrativo (metriche prive di significato fisico).

## Come eseguire

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas xarray netCDF4 scikit-learn torch matplotlib ipywidgets
jupyter lab            # apri early_warning.ipynb
python honest_eval.py  # rigenera la review (baseline, skill score, sweep lead-time)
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
