# ML4ClimateChange — AI4WATER

**Early-warning di ondate di calore** nel bacino del Po, costruito su dati climatici reali
**ERA5 (Copernicus)**. Le canicole fanno impennare la domanda evapotraspirativa e irrigua:
anticiparle di qualche giorno supporta la gestione delle risorse idriche (progetto AI4WATER,
*Proposta 6 — Open Data Climatici*, con i modelli della *Proposta 3*).

## Cosa fa

**Classificazione binaria** (non regressione): dato lo stato meteo degli ultimi **7 giorni**,
prevede se **fra `LEAD` giorni** (default **+3**) sarà in corso un'ondata di calore su una
griglia ERA5 **5×5** (1°×1°, ~0.25°) nella pianura padana.

- **Evento target** — un giorno-cella è "ondata di calore" se `tmax > P90` (90° percentile
  **calcolato solo sul train**, per cella → no leakage) per **≥ 3 giorni consecutivi**.
- **Modelli** — LogReg / RandomForest / SVM (tutti `class_weight="balanced"`) + **LSTM**;
  **tuning** (`GridSearchCV` su `PredefinedSplit`) e **calibrazione** (`CalibratedClassifierCV`).
  Il modello operativo è la **LogReg calibrata**.
- **Output operativo** — probabilità → **4 livelli di allerta** (verde/giallo/arancione/rosso),
  tarati sulla sola validation, e mappe spaziali.
- **Feature chiave** — anomalia climatica (`tmax/tmean − clima(giorno)`), *heat-margin*
  (`tmax − P90`) e soprattutto l'**anomalia di Z500** (geopotenziale 500 hPa): la firma del
  **blocco anticiclonico** che *causa* l'ondata giorni prima — predittore causale, non sintomo.

## Struttura del repository

| File | Ruolo |
|---|---|
| [`early_warning.ipynb`](early_warning.ipynb) | Notebook end-to-end (pipeline completa, EDA, allerta, mappe) |
| `early_warning_model.py` | Definizione della rete `LSTMClassifier` (PyTorch) |
| `early_warning_train.py` | Training (LogReg/RF/SVM + LSTM, tuning, calibrazione) → salva in `results_early_warning/`. Pensato per la **VM/GPU** |
| `early_warning_analyze.py` | Carica i risultati del training e genera grafici/metriche. Eseguito **in locale** |
| [`honest_eval.py`](honest_eval.py) | **Valutazione critica parametrica**: ablation, CV spaziale, reliability, CI bootstrap |
| `download_temps_openmeteo.py` | Temperature ERA5 via **Open-Meteo** (niente coda CDS, secondi/cella) |
| `download_era5_enriched.py` | Variabili ERA5 dal **CDS** (z500, ecc.) + merge dei chunk |
| `run_75y_termiche.sh` / `run_75y_eval.sh` | Orchestratori della valutazione 75 anni (Stadio A / Stadio B) |
| [`REVIEW.md`](REVIEW.md) | Review onesta: ablation, confronto con i baseline e la letteratura |

## Dati

ERA5, box Po (lat 45–46, lon 9–10, 0.25°, giornaliero):

- **Temperature** `tmax/tmin/tmean`: **1950–2024 complete** via Open-Meteo (`models=era5`),
  validate vs CDS (media 0.03 °C, code > 0.2 °C ≤ 0.31 %).
- **Z500** (predittore sinottico): completo per **1950–1983 + 2018–2023** (40/75 anni); i
  restanti 1984–2017 + 2024 **non sono stati scaricati di proposito** (la validazione non li
  richiede — vedi sezione successiva).
- **Dataset demo versionato** `data/era5_daily_enriched_2018_2023.nc` (~880 KB, allow-listato
  in `.gitignore`): il notebook e `honest_eval.py` girano **out-of-the-box** senza account CDS.

## Validazione — fotografia attuale

Le metriche assolute hanno senso solo **confrontate con i baseline** (persistenza, climatologia):
un early-warning vale qualcosa solo se li batte. La validazione è stata fatta su **tre livelli**,
con metriche principali **PR-AUC** (robusta allo sbilanciamento) e **Brier Skill Score** (qualità
delle probabilità vs climatologia). Tutto riproducibile con `honest_eval.py`.

### 1 · Pipeline completa + ablation feature — demo 2018–2023
Il banco di prova del feature engineering (test 2022–2023, LogReg calibrata):

| Modello finale (LogReg + Z500) | F1@0.5 | ROC-AUC | PR-AUC | BSS |
|---|---|---|---|---|
| **modello** | **0.66** | **0.97** | **0.72** | **+0.42** |
| Persistenza (+3gg) | 0.61 | 0.79 | 0.41 | — |
| Climatologia | 0.20 | 0.78 | 0.29 | (rif.) |

Ablation marginale (LEAD=3): base **0.569** → +termiche **0.674** → **+z500 0.722**. Z500
aggiunge **+0.048 PR-AUC** sopra le feature termiche e quasi raddoppia il BSS. Umidità a 2 m e
umidità del suolo (`swvl1`): **testate e scartate con misure** (neutre/negative, segnale già in z500).

### 2 · Robustezza su 75 anni di ERA5 reale — Stadio A (termiche)
La prova che la pipeline regge fuori dal demo: **27.394 giorni** (1950–2024), split
train 1950–2010 / val 2011–2017 / **test 2018–2024**, **CI bootstrap 1000 repliche** (blocchi per
anno). Modello **solo termiche** (z500 ancora parziale), calibrato:

| | F1@0.5 | ROC-AUC | PR-AUC | BSS |
|---|---|---|---|---|
| **LogReg (termiche), test 2018–2024** | 0.639 | 0.960 | **0.720** [0.605, 0.824] | **+0.313** [0.180, 0.431] |

→ La pipeline mantiene **PR-AUC 0.72** su 75 anni: il codice è validato end-to-end su dati reali,
con intervalli di confidenza onesti.

### 3 · Z500 robusto tra epoche — ablation storica 1950–1983
Conferma a **costo zero** (z500 già disponibile per questa fetta), su un'epoca **indipendente** dal
demo: split train 1950–1975 / **test 1978–1983**.

| LEAD=3 ablation | base | +termiche | +z500 |
|---|---|---|---|
| PR-AUC | 0.589 | 0.624 | **0.648** |

Modello finale calibrato (LogReg + z500): ROC-AUC **0.972** · PR-AUC **0.648** [0.505, 0.722] ·
BSS **+0.295** [0.227, 0.359].

→ z500 aggiunge segnale anche qui (**+0.024 PR-AUC**): l'effetto è **robusto tra epoche**, pur più
modesto del demo (coerente con l'attenuazione del guadagno a scala lunga).

### Il risultato chiave: skill che cresce con l'orizzonte
A corto raggio la persistenza meteo è fortissima; il **valore del modello cresce con il lead-time**
— ed è lì che un early-warning serve davvero (più tempo per agire):

| Lead | F1 modello | F1 persistenza | Uplift |
|---|---|---|---|
| +1 gg | 0.83 | 0.85 | ~0 |
| +3 gg | 0.66 | 0.61 | **+0.05** |
| +5 gg | 0.61 | 0.50 | **+0.10** |
| +7 gg | 0.56 | 0.45 | **+0.10** |
| +10 gg | 0.49 | 0.37 | **+0.12** |

![skill vs lead-time](images/early_warning/leadtime_sweep.png)

### Cosa è rimandato (e perché non è un buco di validazione)
Lo **Stadio B** (ablation z500 a 75 anni) richiederebbe i 35 anni di z500 mancanti (~18h di coda
CDS). È stato **rimandato di proposito**: il codice è già validato a 75 anni (livello 2) e il
contributo di z500 è già dimostrato su **due periodi indipendenti** (demo 2018–23 e storico
1978–83). Completarlo sarebbe una **rifinitura**, non un prerequisito di validazione.

## Come eseguire

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Notebook completo (gira sul dataset demo versionato, senza account CDS)
jupyter lab            # apri early_warning.ipynb, Run All

# 2) Valutazione critica sul demo (ablation, CV spaziale, reliability)
.venv/bin/python honest_eval.py

# 3) Valutazione robusta su una finestra estesa (parametrica)
.venv/bin/python honest_eval.py --data data/era5_daily_enriched_1950_2024.nc \
    --train-end 2010 --val-end 2017 --bootstrap 1000 --leads 3 --img-suffix _75y
```

Il download dati esteso (Open-Meteo per le temperature, CDS per z500) è orchestrato da
`run_75y_termiche.sh` (Stadio A) e `run_75y_eval.sh` (Stadio B); richiede `~/.cdsapirc` solo per z500.

## Note metodologiche e limiti

- **Split cronologici** (no shuffle); soglia **P90** e scaler **fit solo sul train** → no leakage.
- **Lead-time ≥ 2** evita la sovrapposizione finestra/target: è vera previsione, non persistenza.
- Per eventi rari si privilegiano **PR-AUC** e **BSS** alla ROC-AUC, gonfiata dagli zeri invernali
  (~0.96 su tutto l'anno, ~0.84 in sola estate JJA).
- **Autocorrelazione spaziale**: 25 celle su 1°×1° ≈ stesso meteo → i CI reali sono più larghi del
  nominale. Quantificata dalla CV leave-cells-out in `honest_eval.py`.
- **Distribution shift**: l'estate 2022 (mega-siccità del Po) raddoppia la prevalenza del test.

Dettagli, confronto con la letteratura e riproduzione completa in [`REVIEW.md`](REVIEW.md).
