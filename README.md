# ML4ClimateChange — AI4WATER

**Early-warning di ondate di calore** sulla **Capitanata / Gargano** (piana di Foggia), costruito
su dati climatici reali **ERA5 (Copernicus)**. Le canicole fanno impennare la domanda
evapotraspirativa e irrigua: anticiparle di qualche giorno supporta la gestione delle risorse
idriche. La Capitanata è il **Capitanata Coastal Irrigation District**, l'unico sito italiano del
progetto **AI4WATER** (*Proposta 6 — Open Data Climatici*, con i modelli della *Proposta 3*).

> La pipeline è stata sviluppata e validata sul **bacino del Po** e poi portata sul sito reale.
> I risultati storici del Po restano documentati sotto: sono la prova che il metodo regge, e il
> termine di paragone del run sulla Capitanata.

## Cosa fa

**Classificazione binaria** (non regressione): dato lo stato meteo degli ultimi **7 giorni**,
prevede se **fra `LEAD` giorni** (default **+3**) sarà in corso un'ondata di calore su una cella
di griglia **ERA5-Land 0.1°** (513 celle di terra sul box `[N 43, W 14, S 40, E 17.5]`).

- **Evento target — due definizioni**, entrambe con soglie calcolate **solo sul train** (no leakage):
  - **Perkins & Alexander 2013** (`--label pa`, la principale): `tmax` sopra il **P90 del proprio
    giorno dell'anno** (finestra ±15 gg) per **≥ 3 giorni consecutivi**. Estremo *relativo* alla
    stagione.
  - **P90 piatto** (`--label flat`, storica): `tmax` sopra un **unico P90 per cella** per ≥ 3 giorni.
    È la definizione dei run sul Po, tenuta per confrontabilità.
- **Modelli** — LogReg / RandomForest / SVM (tutti `class_weight="balanced"`) + **LSTM**;
  **tuning** (`GridSearchCV` su `PredefinedSplit`) e **calibrazione** (`CalibratedClassifierCV`).
  Il modello operativo è la **LogReg calibrata**.
- **Output operativo** — probabilità → **4 livelli di allerta** (verde/giallo/arancione/rosso),
  tarati sulla sola validation, e mappe spaziali.
- **Feature chiave** — anomalia climatica (`tmax/tmean − clima(giorno)`), *heat-margin*
  (`tmax − soglia`) e soprattutto l'**anomalia di Z500** (geopotenziale 500 hPa): la firma del
  **blocco anticiclonico** che *causa* l'ondata giorni prima — predittore causale, non sintomo.

## Struttura del repository

| File | Ruolo |
|---|---|
| [`early_warning.ipynb`](early_warning.ipynb) | Notebook end-to-end (pipeline completa, EDA, allerta, mappe). **Gira ancora sul demo Po**: il porting sui dati Capitanata è il prossimo passo |
| [`honest_eval.py`](honest_eval.py) | **Valutazione critica parametrica**: ablation, CV spaziale, reliability, CI bootstrap. È lo script che produce i numeri ufficiali |
| `code/heatwave/labels.py` | Label Perkins & Alexander (climatologia per giorno-dell'anno, run ≥ 3 gg) |
| `code/heatwave/merge_capitanata.py` | Unisce i 300 file CDS in un solo NetCDF + controlli di sanità |
| `code/heatwave/download_capitanata.py`, `download_z500.py` | Download ERA5-Land e z500 dal CDS (completati) |
| `code/heatwave/*.sbatch` | Job SLURM per merge e valutazione sul cluster (CPU-only) |
| [`CLUSTER.md`](CLUSTER.md) | **Come accedere al cluster, controllare i job, recuperare i dati** |
| `early_warning_model.py` | Definizione della rete `LSTMClassifier` (PyTorch) |
| `early_warning_train.py`, `early_warning_analyze.py` | **Legacy**: si aspettano lo schema `era5_daily_weather_*` della prima linea di lavoro e non sono allineati alla pipeline attuale (`honest_eval.py` + notebook) |
| `download_temps_openmeteo.py`, `download_era5_enriched.py` | Download della fase Po (Open-Meteo per le temperature, CDS per z500) |
| `run_75y_termiche.sh` / `run_75y_eval.sh` | Orchestratori della valutazione 75 anni sul Po (Stadio A / B) |
| [`REVIEW.md`](REVIEW.md) | Review onesta: ablation, confronto con i baseline e la letteratura |

## Dati

**Capitanata (attuale)** — completi, sul cluster (vedi [`CLUSTER.md`](CLUSTER.md) per prenderli):

- **Temperature** ERA5-Land 0.1° `tmax/tmin/tmean`, **1950–2024** (225 file, 27.394 giorni).
  ERA5-Land è *land-only*: delle 1116 celle del box, **513 sono di terra**, le altre si scartano.
- **Z500** ERA5 pressure-levels 0.25° su box sinottico `[N 55, W −5, S 32, E 28]`, **1950–2024**
  (75 file). Ridotto a **indice regionale** (media pesata cos(lat) su `N46 E22 S36 W10`): il blocco
  anticiclonico è sinottico, non di cella.
- Merge in un unico file `data/era5land_capitanata_1950_2024.nc` (96 MB) via `merge_capitanata.py`.

**Po (fase precedente)** — box lat 45–46 / lon 9–10, 0.25°, griglia 5×5. Temperature 1950–2024
complete via Open-Meteo; z500 parziale (40/75 anni). Il **dataset demo versionato**
`data/era5_daily_enriched_2018_2023.nc` (~880 KB, allow-listato in `.gitignore`) fa girare notebook
e `honest_eval.py` **out-of-the-box**, senza account CDS.

## Validazione — fotografia attuale

Le metriche assolute hanno senso solo **confrontate con i baseline** (persistenza, climatologia) e
con la **prevalenza** (il no-skill della PR-AUC). Metriche principali: **PR-AUC** (robusta allo
sbilanciamento) e **Brier Skill Score** (qualità delle probabilità vs climatologia).
Tutto riproducibile con `honest_eval.py`.

### 1 · Capitanata, 75 anni, griglia piena — il run di riferimento

513 celle di terra × 27.394 giorni, split train 1950–2010 / val 2011–2017 / **test 2018–2024**,
LEAD +3, LogReg calibrata + z500, **CI bootstrap 1000 repliche** (blocchi per anno).
Cluster T4, ~1h15m per run. Log: `data/eval_capitanata.log`, `data/eval_capitanata_flat.log`.

| Label | prevalenza | F1@0.5 | ROC-AUC | PR-AUC | BSS |
|---|---|---|---|---|---|
| **Perkins & Alexander** | 0.148 | 0.116 | 0.799 [0.770, 0.825] | **0.398** [0.326, 0.452] | **+0.184** [0.146, 0.210] |
| **P90 piatto** (come Po) | 0.126 | 0.712 | 0.975 [0.969, 0.981] | **0.802** [0.720, 0.857] | **+0.435** [0.327, 0.514] |

Ablation marginale (LEAD=3, PR-AUC):

| | base | +termiche | +z500 |
|---|---|---|---|
| Perkins & Alexander | 0.315 | 0.367 | **0.398** (+0.031) |
| P90 piatto | 0.732 | 0.752 | **0.802** (+0.050) |

**Z500 chiude lo Stadio B.** Sul Po il contributo di z500 a 75 anni non si era mai potuto misurare
(mancavano 35 anni di download). Qui è misurato su tutti i 75: **+0.031 / +0.050 PR-AUC** a seconda
della label, in linea con il **+0.048** del demo Po. Il predittore causale regge.

### 2 · Il risultato metodologico: quanto conta la definizione di ondata di calore

Le due righe della tabella sopra vengono dagli **stessi identici dati**, stesso modello, stesso
split: cambia **solo la definizione di label**. Il divario 0.802 → 0.398 non è il sito, è la label.

Il motivo è che la label piatta confronta `tmax` con **un'unica soglia annuale**, quindi marca
quasi solo giorni estivi: un modello che riceve seno/coseno del giorno dell'anno e temperature
assolute la indovina in larga parte **riconoscendo la stagione**. La label Perkins & Alexander
confronta invece ogni giorno con **la climatologia del proprio giorno dell'anno**: solo il **35%**
dei positivi cade in giugno–agosto, e la scorciatoia stagionale sparisce.

Due conseguenze da tenere presenti:

- **Il PR-AUC 0.72 del Po era in parte un rilevatore di stagione.** Con la stessa label piatta, la
  Capitanata fa **0.802**, cioè *meglio* del Po — il sito non è il problema.
- **PR-AUC 0.398 contro prevalenza 0.148 è 2.7× il no-skill** su un compito onestamente più
  difficile e più vicino a quello che serve (riconoscere l'eccezionalità *relativa*, che è ciò che
  stressa il sistema irriguo anche fuori dal picco estivo).

### 3 · Validazione storica sul Po (fase precedente)

**Demo 2018–2023** (test 2022–2023, LogReg calibrata + z500), il banco di prova del feature
engineering:

| | F1@0.5 | ROC-AUC | PR-AUC | BSS |
|---|---|---|---|---|
| **modello** | **0.66** | **0.97** | **0.72** | **+0.42** |
| Persistenza (+3gg) | 0.61 | 0.79 | 0.41 | — |
| Climatologia | 0.20 | 0.78 | 0.29 | (rif.) |

Ablation: base **0.569** → +termiche **0.674** → **+z500 0.722** (+0.048). Umidità a 2 m e umidità
del suolo (`swvl1`): **testate e scartate con misure** (neutre/negative, segnale già in z500).

**Stadio A, 75 anni** (1950–2024, test 2018–2024, solo termiche, bootstrap 1000):
PR-AUC **0.720** [0.605, 0.824] · BSS **+0.313** [0.180, 0.431] · ROC-AUC 0.960 · F1 0.639.

**Ablation storica 1950–1983** (train 1950–75 / test 1978–83), epoca indipendente dal demo:
PR-AUC base 0.589 → +termiche 0.624 → **+z500 0.648** (+0.024) · BSS **+0.295** [0.227, 0.359].

### 4 · Skill che cresce con l'orizzonte (Po)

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

## Come eseguire

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Notebook completo (gira sul dataset demo versionato, senza account CDS)
jupyter lab            # apri early_warning.ipynb, Run All

# 2) Valutazione critica sul demo Po (ablation, CV spaziale, reliability)
.venv/bin/python honest_eval.py

# 3) Merge dei file CDS Capitanata in un solo NetCDF
.venv/bin/python code/heatwave/merge_capitanata.py \
    --temp-dir data/gargano --z500-dir data/z500 --out data/era5land_capitanata_1950_2024.nc

# 4) Valutazione Capitanata (--float32 serve: 513 celle x 27k giorni)
.venv/bin/python honest_eval.py --data data/era5land_capitanata_1950_2024.nc \
    --train-end 2010 --val-end 2017 --label pa --float32 \
    --bootstrap 1000 --leads 3 --img-suffix _capitanata
```

Il punto 4 chiede ~23 GB di RAM e ~1h15m: sul cluster si lancia con
`sbatch code/heatwave/eval_capitanata.sbatch <stesse opzioni>` — vedi [`CLUSTER.md`](CLUSTER.md).

## Note metodologiche e limiti

- **Split cronologici** (no shuffle); soglie e scaler **fit solo sul train** → no leakage.
- **Lead-time ≥ 2** evita la sovrapposizione finestra/target: è vera previsione, non persistenza.
- Per eventi rari si privilegiano **PR-AUC** e **BSS** alla ROC-AUC, gonfiata dagli zeri invernali.
- **La definizione di label domina il confronto fra siti**: numeri ottenuti con label diverse non
  sono paragonabili (vedi §2). Nel confrontare con la letteratura, verificare quale definizione usa.
- **F1@0.5 non è il numero operativo** con label Perkins & Alexander: a prevalenza 0.148 e modello
  calibrato quasi nessun giorno supera il 50% (recall 0.065). La soglia va scelta cost-sensitive
  (FN costa più di FP) come nella sezione 8 del notebook.
- **Distribution shift / riscaldamento**: le soglie sono fissate sul 1950–2010 e il test 2018–2024 è
  più caldo → prevalenza di test più alta dell'attesa e **sotto-previsione sistematica** visibile nel
  reliability diagram (`images/early_warning/reliability_capitanata.png`). Stesso fenomeno già visto
  sul Po (prevalenza test 12.5% vs ~9% storico), qui più marcato.
- **Autocorrelazione spaziale**: celle vicine a 0.1° hanno lo stesso meteo → i CI reali sono più
  larghi del nominale. Quantificata dalla CV leave-cells-out in `honest_eval.py`.
- **Riproducibilità**: le versioni delle librerie sul cluster (Python 3.10) non coincidono con
  `requirements.txt` (Python 3.13) → possibili differenze sull'ultima cifra decimale.

Dettagli, confronto con la letteratura e riproduzione completa in [`REVIEW.md`](REVIEW.md).
