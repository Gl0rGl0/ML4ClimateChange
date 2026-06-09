# Panoramica del progetto ML4ClimateChange

Documento di orientamento per chi entra nel codebase. Descrive obiettivi, struttura,
dati, pipeline, modelli, metriche e tutti i dettagli rilevanti per lavorarci.

---

## 1. Contesto e obiettivo

Il progetto si chiama **AI4WATER** e rientra nella *Proposta 6 — Open Data Climatici*
del corso di Machine Learning / Data Mining. L'obiettivo è costruire un sistema di
**early-warning per le ondate di calore** nel **bacino del Po** (Pianura Padana /
Prealpi, lat 45–46, lon 9–10).

Il tema è idrologico: le ondate di calore fanno impennare la domanda evapotraspirativa
e irrigua e, in concomitanza con la siccità, sono il principale driver di **stress
idrico**. Anticiparle con qualche giorno di preavviso supporta la gestione delle
risorse idriche (allocazione, irrigazione, allerta deficit).

Il task è **classificazione binaria** — non regressione di temperatura — con
**orizzonte di previsione fisso a +3 giorni** (configurabile tramite la costante
`LEAD`). "Classificazione" qui significa: dato lo stato meteorologico degli ultimi 7
giorni, si prevede se fra `LEAD` giorni sarà in corso un'ondata di calore.

---

## 2. Struttura del repository

```
ML4ClimateChange/
│
├── early_warning.ipynb          # notebook principale: pipeline end-to-end
├── honest_eval.py               # script di valutazione critica (ablation, CV spaziale, reliability)
├── download_era5_enriched.py    # scarica dati ERA5 dal CDS Copernicus
├── download_swvl1_arco.py       # scarica umidità suolo da ARCO-ERA5 (Google Cloud, fallback)
│
├── data/
│   └── era5_daily_enriched_2018_2023.nc   # dataset versionato (vedi .gitignore)
│
├── images/early_warning/        # grafici generati dal notebook e da honest_eval.py
│   ├── eda_overview.png
│   ├── eda_correlation.png
│   ├── feature_importance.png
│   ├── confusion_matrices.png
│   ├── heatwave_detection_test.png
│   ├── heatwave_alert_levels.png
│   ├── heatwave_alert_map.png
│   ├── heatwave_precision_vs_recall.png
│   ├── heatwave_roc_curve.png
│   ├── leadtime_sweep.png
│   └── reliability.png
│
├── README.md                    # overview pubblica con i risultati finali
├── REVIEW.md                    # valutazione onesta critica, ablation e confronto letteratura
├── PANORAMICA.md                # questo file
│
├── docs/                        # notebook didattici del corso (non modificare)
└── CDS/                         # notebook tutorial del Copernicus CDS (non modificare)
```

### Branch

- `main`: branch di default
- `early-warning`: branch attivo di sviluppo (tutto il lavoro vero è qui)

Il `.gitignore` esclude i file `.nc` generici ma **include esplicitamente**
`data/era5_daily_enriched_2018_2023.nc` per riproducibilità (è piccolo, ~400 KB).

---

## 3. Dati

### Sorgente

**ERA5** — la rereanalisi climatica del Centro Europeo (ECMWF), distribuita da
**Copernicus CDS** (`cds.climate.copernicus.eu`). Risoluzione spaziale 0.25°, risoluzione
temporale giornaliera (statistiche daily da oraria).

### Area geografica

Griglia **5×5 celle** su un riquadro di 1°×1°:
- latitudini: 45.0, 45.25, 45.5, 45.75, 46.0
- longitudini: 9.0, 9.25, 9.5, 9.75, 10.0

Corrisponde alla pianura padana centrale / zona pedemontana lombarda.

**Nota critica**: 25 celle su soli 1°×1° sono **fortemente autocorrelate** spazialmente.
Di fatto rappresentano quasi lo stesso stato meteorologico. Trattarle come campioni
indipendenti gonfia le metriche; gli intervalli di confidenza reali sono molto più ampi.

### File dati

`data/era5_daily_enriched_2018_2023.nc` — NetCDF4, dimensioni `(time=2191, lat=5, lon=5)`.

Variabili presenti:
| variabile | unità | descrizione |
|-----------|-------|-------------|
| `tmax`    | °C    | temperatura massima giornaliera a 2m |
| `tmin`    | °C    | temperatura minima giornaliera a 2m |
| `tmean`   | °C    | temperatura media giornaliera a 2m |
| `dewpoint`| °C    | temperatura di rugiada media giornaliera a 2m |
| `z500`    | m²/s² | geopotenziale a 500 hPa (media giornaliera) |
| `swvl1`   | m³/m³ | umidità volumetrica del suolo (strato 1) |

Le temperature sono scaricate in K e convertite in °C nel notebook/script.
`z500` e `swvl1` restano nelle loro unità fisiche.

### Come scaricare/aggiornare i dati

**Via CDS (metodo principale):**
```bash
python download_era5_enriched.py
# oppure, per una finestra estesa (modello più robusto):
python download_era5_enriched.py --start 1950 --end 2024 --vars tmax tmin tmean z500
```
Richiede un account CDS con credenziali in `~/.cdsapirc`. Lo script è **riprendibile**
(salta i chunk già scaricati). Produce `data/era5_daily_enriched_{start}_{end}.nc`.

**Via ARCO-ERA5 (fallback per `swvl1` quando il CDS single-levels è down):**
```bash
python download_swvl1_arco.py       # scarica e monta nel file enriched esistente
python download_swvl1_arco.py --test  # valida la logica su 1 settimana
```
Usa Google Cloud Storage (accesso anonimo, ~210 GB di transfer, ~2h). Richiede
`gcsfs` e `zarr`.

**Fallback sintetico**: se il file `.nc` non esiste all'avvio del notebook, viene
generato un dataset sintetico dimostrativo con la stessa struttura. Le metriche
risultanti non hanno significato fisico — serve solo per mostrare che il codice gira.

---

## 4. Definizione dell'evento target

Un giorno `t` alla cella `c` è etichettato **ondata di calore** se:
```
tmax[t, c] > P90_train[c]  AND  tmax[t-1, c] > P90_train[c]  AND  tmax[t-2, c] > P90_train[c]
```
Ovvero: la temperatura massima supera il **90° percentile del training set** (calcolato
per cella, solo sul train → no data leakage) per **almeno 3 giorni consecutivi**.

La soglia P90 è **per cella**: tiene conto del gradiente altitudinale tra pianura e Prealpi.

**Prevalenza** (% di giorni-cella in canicola):
- train 2018-2020: **5.0%**
- val 2021: **4.6%**
- test 2022-2023: **9.6%** (anomalo: estate 2022 = mega-siccità del Po)

Il distribution shift train→test (prevalenza ~2×) è un limite dichiarato: rende
instabile il trasferimento della soglia operativa da validation a test.

---

## 5. Split cronologico

Il progetto usa uno **split temporale a 3 vie** senza shuffle — l'unica scelta
corretta per serie storiche (lo shuffle creerebbe data leakage temporale):

| split | anni | giorni | uso |
|-------|------|--------|-----|
| train | 2018–2020 | 1096 | fit modelli, scaler, soglia P90, climatologia |
| val | 2021 | 365 | tuning iperparametri, soglie di allerta |
| test | 2022–2023 | 730 | valutazione finale (mai toccato durante lo sviluppo) |

Le finestre temporali tra split si sovrappongono di `look_back` giorni (7) ai bordi
per non perdere campioni — ma il **target** non torna mai indietro nel tempo.

---

## 6. Feature engineering

### Feature base (termiche grezze)
- `tmax`, `tmin`, `tmean`: temperature assolute
- `trange = tmax - tmin`: escursione termica (notti calde = meno recupero)
- `humidity = tmean - dewpoint`: scarto da punto di rugiada (piccolo = afa) — **presente ma neutra nel modello finale**

### Feature fisiche (anomalia climatica)
Calcolate rispetto alla climatologia giornaliera **fit solo sul train**:
- `tmax_anom = tmax - media_train(tmax | stesso giorno dell'anno)`: quanto fa caldo rispetto al normale stagionale
- `tmean_anom`: stessa cosa per la temperatura media
- `margin = tmax - P90_train`: distanza dalla soglia (quanto siamo dentro/oltre la canicola)

Queste feature sono il salto principale: danno al modello il segnale "quanto fa caldo
rispetto alla norma", non solo il valore assoluto. Portano PR-AUC da 0.569 a 0.674.

### Predittore sinottico/causale (il più importante)
- `z500_anom = z500 - media_train(z500 | stesso giorno dell'anno)`: anomalia del
  geopotenziale a 500 hPa.

Z500 è la firma del **blocco anticiclonico** che *causa* l'ondata di calore, visibile
giorni prima come una cupola di alta pressione in quota. È la causa fisica, non il
sintomo termico. Aggiunto sopra le feature termiche, porta PR-AUC 0.674 → 0.722 e
BSS +0.36 → +0.42 — il singolo contributo più grande.

### Feature temporali cicliche
- `sin(2π·doy/365.25)` e `cos(2π·doy/365.25)`: stagionalità senza discontinuità

### Feature escluse dal modello finale (testate e scartate con misure)
- `humidity` (tmean − dewpoint): neutra/leggermente negativa — il segnale è già in z500
- `swvl1_anom` (umidità suolo): neutra/negativa, peggiora a lungo raggio — ridondante con z500

### Finestra temporale

Per ogni cella e ogni giorno target, si costruisce una finestra di **7 giorni**
(`LOOK_BACK = 7`) di tutte le feature. La finestra viene appiattita in un vettore
di dimensione `7 × n_feat` per i modelli sklearn, o mantenuta come sequenza `(7, n_feat)`
per la LSTM.

### Orizzonte di previsione (`LEAD`)

```python
LEAD = 3  # default
horizon = look_back - 1 + LEAD  # = 9
# finestra [t .. t+6] -> target = canicola al giorno t+9
```

Con `LEAD ≥ 2`, il giorno target e i giorni adiacenti **non ricadono nella finestra**
di input: è vera previsione anticipata, non persistenza mascherata.

---

## 7. Modelli

### 7.1 Modelli scikit-learn

Tutti usano `class_weight="balanced"` per compensare lo sbilanciamento delle classi
(~5% positivi nel training).

| modello | note |
|---------|------|
| `LogisticRegression` | solver=lbfgs, max_iter=1000 — **modello operativo** scelto |
| `RandomForestClassifier` | n_estimators=200/300, class_weight=balanced |
| `SVC` | gamma=scale, probability=True (deprecato in sklearn 1.9+) |

Il tuning usa `GridSearchCV` con `PredefinedSplit` (train=−1, val=0) e metrica F1.
Questo equivale a una singola fold non-shufflata: è corretto per serie temporali.

Parametri cercati:
- LogReg: `C ∈ {0.3, 1.0, 3.0}` → ottimale C=3.0
- RF: `max_depth ∈ {10, None}`, `min_samples_leaf ∈ {1, 20}` → ottimale depth=None, leaf=20
- SVM: `C ∈ {1.0, 10.0}` → ottimale C=10.0

Il `refit=False` nel GridSearch è intenzionale: il modello viene refittato
**solo sul train** dopo aver trovato i best params, per non contaminare la val.

### 7.2 LSTM (PyTorch)

Architettura:
```
LSTM(input=n_feat, hidden=48, layers=1) → Linear(48→16) → ReLU → Dropout(0.2) → Linear(16→1)
```
Training:
- loss: `BCEWithLogitsLoss` con `pos_weight = n_neg/n_pos` (bilancia classi)
- optimizer: Adam, lr=1e-3, weight_decay=1e-5
- early stopping su validation loss con patience=6, max 40 epoche
- tipicamente stoppa intorno all'epoca 8

Output: sigmoid applicata ai logits → probabilità.

### 7.3 Calibrazione

Il modello operativo (LogReg) viene calibrato con `CalibratedClassifierCV(method="sigmoid", cv=3)`.
La calibrazione risolve il problema del RF (che ha probabilità mal calibrate) e migliora
la qualità probabilistica della LogReg. Il Brier Score del modello calibrato è ~0.046.

La calibrazione è fondamentale per i **livelli di allerta**, che dipendono da soglie
su probabilità affidabili.

---

## 8. Soglie operative e livelli di allerta

Le soglie vengono ricavate **esclusivamente sulla validation 2021**, mai toccando il test.

**Soglia default (0.5):** usata per confronto diretto con i baseline.

**Soglia operativa (alta precision):** massimizza F0.5 (che pesa la precision il doppio
del recall) sulla validation → tipicamente ~0.54. Produce meno falsi allarmi.

**4 livelli di allerta:**
| livello | colore | soglia | semantica |
|---------|--------|--------|-----------|
| 0 | verde | p < thr_giallo | nessuna allerta |
| 1 | giallo | p ≥ thr_giallo | attenzione (recall ~95%) |
| 2 | arancione | p ≥ thr_arancione | allerta (max F0.5 su val) |
| 3 | rosso | p ≥ thr_rosso | allerta severa (precision ~95%) |

Soglie tipiche: giallo=0.013, arancione=0.540, rosso=0.773.

Quota di eventi reali per livello (test 2022-2023):
- verde: ~0% canicole reali (14106 giorni-cella)
- giallo: ~32% (3091 giorni-cella)
- arancione: ~63% (527 giorni-cella)
- rosso: ~84% (476 giorni-cella)

---

## 9. Metriche di valutazione

### Metriche usate e perché

| metrica | uso |
|---------|-----|
| **PR-AUC** | metrica principale per classi sbilanciate: non è gonfiata dagli zeri |
| **Brier Skill Score (BSS)** | qualità delle probabilità calibrate vs climatologia: >0 = meglio |
| **F1@0.5** | compromesso precision/recall alla soglia di default |
| **ROC-AUC** | utile ma fuorviante su tutto l'anno (gonfiata dagli zeri invernali) |

**Nota sulla ROC-AUC**: 0.967 su tutto l'anno scende a 0.835 in sola estate (JJA).
La cifra alta è in larga parte merito degli zeri invernali banali da classificare.
Confrontare sempre i numeri su tutto-anno con quelli in sola JJA.

**Nota sul BSS**: 0 = uguale alla climatologia, >0 = meglio, 1 = perfetto.
BSS +0.42 è un risultato molto buono per questo tipo di task.

### Baseline obbligatori

Un modello ha valore solo se **batte entrambi questi baseline**:

1. **Persistenza (+LEAD gg)**: "è canicola fra 3 giorni se è canicola oggi". Fortissima
   a breve termine: a +1gg ha F1=0.85.

2. **Climatologia**: probabilità = frequenza storica per giorno dell'anno (dal train).
   Usata come riferimento del BSS.

3. **Majority (sempre "no")**: baseline degenere, utile per sanity check.

---

## 10. Risultati finali (test 2022–2023, LEAD=3)

| | F1@0.5 | ROC-AUC | PR-AUC | BSS |
|---|---|---|---|---|
| **LogReg + Z500 (tuned + calibrato)** | **0.665** | **0.967** | **0.722** | **+0.423** |
| LSTM | 0.590 | 0.945 | 0.554 | — |
| RandomForest (tuned) | 0.594 | 0.948 | 0.508 | — |
| SVM (tuned) | 0.558 | 0.943 | 0.535 | — |
| Persistenza (+3gg) | 0.613 | 0.786 | 0.413 | — |
| Climatologia | 0.197 | 0.777 | 0.289 | (rif.) |

### Skill vs lead-time (il risultato più importante)

| Lead | F1 modello | F1 persistenza | Uplift |
|------|-----------|----------------|--------|
| +1 gg | 0.83 | 0.85 | −0.02 |
| +3 gg | 0.66 | 0.61 | **+0.05** |
| +5 gg | 0.61 | 0.50 | **+0.10** |
| +7 gg | 0.56 | 0.45 | **+0.10** |
| +10 gg | 0.49 | 0.37 | **+0.12** |

A breve termine la persistenza è imbattibile. Il valore del modello cresce con
l'orizzonte — è da +5gg in poi che un early-warning è davvero utile.

---

## 11. Struttura del notebook `early_warning.ipynb`

Il notebook è organizzato in 13 sezioni numerate:

| sezione | titolo | cosa fa |
|---------|--------|---------|
| Setup | Setup | import, cartelle, helper `save_fig` |
| 1 | Data Loading | carica il `.nc`; fallback sintetico se manca |
| 2 | Heat Wave Labeling | definisce P90 e la label `heatwave`; split cronologico |
| 2b | EDA | distribuzioni, stagionalità, prevalenza, correlazione feature |
| 3 | Feature Engineering | trange, anomalie climatiche, margin, z500_anom, finestra 7gg |
| 4 | Classification Models | fit LogReg / RF / SVM, confusion matrix, ROC-AUC |
| 5 | LSTM Classifier | architettura, training con early stopping, confronto 4 modelli |
| 6 | Tuning + Calibrazione | GridSearchCV su PredefinedSplit, CalibratedClassifierCV |
| 6b | Feature Importance | importanza RF per feature e per giorno della finestra |
| 7 | Performance Curves | curve PR e ROC del modello operativo calibrato |
| 8 | Operational Threshold | soglia F0.5 su validation, confusion matrix a confronto |
| 8b | Confusion Matrices | visualizzazione soglia 0.5 vs soglia operativa |
| 9 | Alert Levels | 4 livelli verde/giallo/arancione/rosso, tarati su val |
| 10 | Visualizzazione temporale | timeline allerta per una cella; mappa spaziale giorno-per-giorno |
| 11 | Validazione onesta | confronto baseline, BSS, JJA, sweep lead-time |
| 12 | Mappa spaziale | griglia 5×5, slider ipywidgets per esplorare giorni del test |
| 13 | Conclusioni | risultati onesti, scelte metodologiche, limiti dichiarati |

---

## 12. `honest_eval.py` — Script di valutazione critica

Separato dal notebook per non appesantirlo. Genera le evidenze che supportano `REVIEW.md`.
Fa **tre cose che il notebook non fa**:

1. **Ablation a 4 livelli**: confronta feature base → +termiche → +z500 → +z500+suolo
   per LEAD = 3, 5, 7. Isola il contributo marginale di ogni gruppo di feature.

2. **CV spaziale leave-cells-out**: trena su 80% delle celle, testa sul 20% restante
   (stesso periodo temporale). Dimostra che valutare spazialmente senza separare nel
   tempo è ingannevole (RF F1=0.878 spaziale vs 0.270 temporale).

3. **Reliability diagram**: visualizza la calibrazione del modello operativo (probabilità
   predetta vs frequenza reale osservata). Salva in `images/early_warning/reliability.png`.

Esecuzione: `.venv/bin/python honest_eval.py`

---

## 13. `download_era5_enriched.py` — Downloader CDS

Scarica le variabili ERA5 tramite l'API CDS (libreria `ecmwf-datastores`).

Parametri principali:
```
--start INT       anno iniziale (default 2018)
--end INT         anno finale incluso (default 2023)
--area N W S E    bounding box (default: 46 9 45 10, zona Po)
--vars V [V ...]  sottoinsieme di variabili (default: tutte)
--out FILE        file di output (default: auto in ./data/)
--chunk-dir DIR   cartella dei chunk temporanei
```

Logica: scarica un chunk per `(variabile, anno)` → riprende se interrotto → alla fine
concatena tutto in un unico NetCDF. Z500 viene scaricata dalla collection
`derived-era5-pressure-levels-daily-statistics` con `pressure_level=["500"]`.

Per il modello finale (snello, finestra estesa):
```bash
python download_era5_enriched.py --start 1950 --end 2024 --vars tmax tmin tmean z500
```

---

## 14. `download_swvl1_arco.py` — Downloader ARCO-ERA5

Fallback per `swvl1` quando il CDS single-levels è irraggiungibile. Usa lo store
Zarr pubblico di ERA5 su Google Cloud (`gs://gcp-public-data-arco-era5`).

Il chunking di ARCO è `(1h, globo)` → per 6 anni di dati sul riquadro del Po servono
~52k chunk (~210 GB di transfer) per tenerne 25 celle. Lento (~2h) ma fattibile.

Richiede: `gcsfs`, `zarr`, `dask`.

Dopo il download, `merge_into_enriched()` monta `swvl1` nel file `.nc` esistente
con un rename atomico (`.nc` → `.nc.tmp` → `.nc`).

---

## 15. Dipendenze Python

```
numpy pandas xarray netCDF4 scikit-learn torch matplotlib ipywidgets
ecmwf-datastores          # per download_era5_enriched.py
gcsfs zarr dask           # per download_swvl1_arco.py
```

Setup:
```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas xarray netCDF4 scikit-learn torch matplotlib ipywidgets
pip install gcsfs zarr dask
jupyter lab
```

Python >= 3.7 (asserito nel notebook).

**Nota**: `SVC(probability=True)` è deprecato in sklearn >= 1.9. Il progetto usa
`CalibratedClassifierCV(SVC(), ensemble=False)` come sostituto nel tuning, ma
la sezione 4 lancia ancora il warning. Non è un errore.

---

## 16. Limiti dichiarati e possibili estensioni

### Limiti attuali
- **Autocorrelazione spaziale**: 25 celle su 1°×1° ≈ stesso meteo. I CI reali sono
  molto più ampi di quelli nominali. La CV leave-cells-out di `honest_eval.py` lo quantifica.
- **Distribution shift 2022**: prevalenza test ~2× il train. Il 2022 è un anno anomalo
  (mega-siccità del Po). La soglia ottimale su val è instabile sul test.
- **Finestra demo 2018-2023**: solo 6 anni, pochi eventi indipendenti. Le metriche hanno
  CI larghi.
- **Griglia piccola**: un solo grado quadrato. Non rappresenta eterogeneità alpina/padana.

### Estensioni naturali
- **Finestra temporale estesa**: `--start 1950 --end 2024` → ~75 anni, decine di eventi
  indipendenti, CI molto più stretti. Lo script di download lo supporta già.
- **Area più grande**: aumentare il bounding box per coprire l'intero bacino del Po.
- **Soglia adattiva**: la prevalenza varia per anno/stagione; una soglia che si adatta
  al distribution shift potrebbe migliorare la robustezza.
- **Ensemble calibrato**: combinare LogReg + LSTM con calibrazione ensemble.

---

## 17. Come riprodurre tutto da zero

```bash
# 1. Setup ambiente
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas xarray netCDF4 scikit-learn torch matplotlib ipywidgets
pip install ecmwf-datastores  # per il download CDS

# 2. (opzionale) scarica dati aggiornati/estesi — richiede account CDS
python download_era5_enriched.py  # default: 2018-2023

# 3. Esegui il notebook completo
jupyter lab  # apri early_warning.ipynb, Run All

# 4. Rigenera la review critica (ablation, CV spaziale, reliability)
.venv/bin/python honest_eval.py
```

Se il file `.nc` è già presente (è versionato nel repo), il passo 2 è opzionale.

---

## 18. Punti di attenzione per chi lavora sul codice

1. **Non usare shuffle nelle CV**: le serie temporali richiedono split cronologici.
   `PredefinedSplit` è la soluzione corretta.

2. **Soglia P90 e scaler fit solo sul train**: qualsiasi feature derivata da statistiche
   (percentili, medie climatologiche) va calcolata **esclusivamente** sui dati di training
   e poi applicata (non refittata) su val/test.

3. **LEAD ≥ 2 obbligatorio** per evitare overlap tra finestra e target. LEAD=1 è quasi
   equivalente alla persistenza e non è una "previsione" vera.

4. **Il modello operativo è sempre LogReg**: tutte le sezioni di allerta, mappe e
   visualizzazione usano `op_model` (LogReg calibrato). Se si cambia il modello
   operativo, aggiornare `op_name` e `op_model`.

5. **Le soglie di allerta derivano dalla validation**: non toccare il test per scegliere
   le soglie. Il design attuale è già corretto.

6. **`swvl1` non entra nel modello finale**: è nel file `.nc` e nel `FEAT_STACK` del
   notebook c'è un commento esplicito. Non aggiungerla per default — l'ablation mostra
   che è neutra/negativa.

7. **Il fallback sintetico produce metriche prive di senso fisico**: se vedi numeri
   diversi da quelli in README/REVIEW, controlla che il file `.nc` sia presente.

8. **Branch di lavoro: `early-warning`**: il `main` è il branch pubblico/stabile.
   Sviluppare su `early-warning` e fare merge quando consolidato.
