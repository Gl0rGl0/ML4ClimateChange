# ML4ClimateChange — AI4WATER

**Early-warning di ondate di calore** sulla **Capitanata / Gargano** (piana di Foggia), costruito
su dati climatici reali **ERA5 (Copernicus)**. Le canicole fanno impennare la domanda
evapotraspirativa e irrigua: anticiparle di qualche giorno supporta la gestione delle risorse
idriche. La Capitanata è il **Capitanata Coastal Irrigation District**, l'unico sito italiano del
progetto **AI4WATER** (*Proposta 6 — Open Data Climatici*, con i modelli della *Proposta 3*).

> **Stato esperimenti (24 agosto 2026):** il full tuning omogeneo sul train
> completo e' terminato. Protocollo, tutte le 19 configurazioni, log, metriche,
> soglie, bootstrap, limiti e interpretazione sono versionati nella fonte
> canonica
> [`results/capitanata_full_tuning_20260824_103fbaf/`](results/capitanata_full_tuning_20260824_103fbaf/).
> La 1D-CNN e' il vincitore selezionato sulla validation; sul test la Logistic
> Regression ottiene le metriche di ranking e F1 migliori. Lo snapshot del
> [23 agosto](results/capitanata_homogeneous_20260823_eebc9d9/) resta il pilot.
> I confronti numerici storici riportati piu' sotto usano protocolli differenti
> e non vanno presentati come risultati finali.

> La pipeline e' stata sviluppata inizialmente sul **bacino del Po** e poi portata
> sul caso di studio reale della Capitanata. I risultati del Po restano come
> contesto storico, ma usano protocolli diversi e non dimostrano da soli la
> prestazione del benchmark finale.

---

## Cosa fa

**Classificazione binaria** (non regressione): dato lo stato meteo degli ultimi **7 giorni**,
prevede se **fra `LEAD` giorni** (default **+3**) sarà in corso un'ondata di calore su una cella
di griglia **ERA5-Land 0.1°** (513 celle di terra sul box `[N 43, W 14, S 40, E 17.5]`).

- **Evento target — due definizioni**, entrambe con soglie calcolate **solo sul train** (no leakage):
  - **Variante CTX90pct ispirata a Perkins & Alexander** (`--label pa`, usata nel
    benchmark finale): `tmax` sopra il **P90 del proprio giorno dell'anno**
    (finestra ±15 gg) per **≥ 3 giorni consecutivi**. Non e'
    un'implementazione letterale completa dello standard pubblicato.
  - **P90 piatto** (`--label flat`, storica): `tmax` sopra un **unico P90 per cella** per ≥ 3 giorni.
    È la definizione dei run sul Po, tenuta per confrontabilità.
- **Confronto finale** — Logistic Regression, Decision Tree, Random Forest,
  LSTM, 1D-CNN e BiLSTM + Attention sul train completo; SVM RBF resta nel solo
  benchmark reduced da 50.000 righe per ragioni di scalabilita'.
- **Output** — score binari, soglie scelte sulla validation, metriche, reliability
  e mappe prototipali. I quattro livelli di allerta sono una visualizzazione del
  prototipo: il full tuning mostra che gli score non sono ancora probabilita'
  operative calibrate.
- **Feature chiave** — anomalia climatica (`tmax/tmean − clima(giorno)`), *heat-margin*
  (`tmax − soglia`) e soprattutto l'**anomalia di Z500** (geopotenziale 500 hPa): la firma del
  **blocco anticiclonico** associato alle ondate: e' un predittore sinottico
  fisicamente motivato, non una prova causale prodotta dal benchmark.

---

## Struttura del repository

| File / Cartella | Ruolo |
|---|---|
| [`src/`](src/) | **Codice sorgente modulare**: `data/` (labeling e merge), `models/` (architetture PyTorch/sklearn), `training/` (script di addestramento), `evaluation/` (protocolli, metriche, benchmark) e `visualization/` (plot e mappe). |
| [`scripts/`](scripts/) | **Script operativi**: `download/` (script CDS/OpenMeteo) e `slurm/` (job batch `.sbatch` e launcher `submit_*.sh`). |
| [`notebooks/`](notebooks/) | Notebook di esperimenti ed early-warning ([`early_warning.ipynb`](notebooks/early_warning.ipynb)). |
| [`docs/`](docs/) | Documentazione di progetto: [`runbooks/`](docs/runbooks/) (procedure e cluster), [`paper/`](docs/paper/) (relazione LaTeX e presentazione), [`tutorials/`](docs/tutorials/) (notebook didattici). |
| [`results/`](results/) | Risultati sperimentali, metriche, snapshot di run canonici e figure ([`results/figures/`](results/figures/)). |
| [`tests/`](tests/) | Test di unità e validazione del protocollo dati e modelli. |

---

## Dati

**Capitanata (attuale)** — completi, sul cluster e in locale (`data/`):

- **Temperature** ERA5-Land 0.1° `tmax/tmin/tmean`, **1950–2024** (225 file, 27.394 giorni).
  ERA5-Land è *land-only*: delle 1116 celle del box, **513 sono di terra**, le altre si scartano.
- **Z500** ERA5 pressure-levels 0.25° su box sinottico `[N 55, W −5, S 32, E 28]`, **1950–2024**
  (75 file). Ridotto a **indice regionale** (media pesata cos(lat) su `N46 E22 S36 W10`): il blocco
  anticiclonico è sinottico, non di cella.
- Merge in un unico file `data/era5land_capitanata_1950_2024.nc` (96 MB) via `merge_capitanata.py`.
- Dati scaricati in locale sotto `data/gargano/` e `data/z500/` (~815 MB).

---

## Validazione & Risultati Sperimentali

### 1 · Capitanata, 75 anni, griglia piena — Run storico `honest_eval`

513 celle di terra × 27.394 giorni, split train 1950–2010 / val 2011–2017 / **test 2018–2024**,
LEAD +3, LogReg calibrata + z500, **CI bootstrap 1000 repliche** (blocchi per anno).

| Label | prevalenza | F1@0.5 | ROC-AUC | PR-AUC | BSS |
|---|---|---|---|---|---|
| **Perkins & Alexander** | 0.148 | 0.116 | 0.799 [0.770, 0.825] | **0.398** [0.326, 0.452] | **+0.184** [0.146, 0.210] |
| **P90 piatto** (come Po) | 0.126 | 0.712 | 0.975 [0.969, 0.981] | **0.802** [0.720, 0.857] | **+0.435** [0.327, 0.514] |

Ablation marginale (LEAD=3, PR-AUC):

| | base | +termiche | +z500 |
|---|---|---|---|
| Perkins & Alexander | 0.315 | 0.367 | **0.398** (+0.031) |
| P90 piatto | 0.732 | 0.752 | **0.802** (+0.050) |

---

### 2 · Addestramento Comparativo Modelli (`train_capitanata_models.py`)

Lo script addestra e confronta 6 modelli:
1. **Logistic Regression** (Linear Baseline)
2. **Decision Tree Classifier** (`max_depth=10`)
3. **Random Forest Classifier** (`n_estimators=100`)
4. **Support Vector Machine (SVM RBF)**
5. **PyTorch LSTM Classifier** (Rete neurale ricorsiva)
6. **PyTorch 1D-CNN Classifier** (Rete neurale convoluzionale)

#### Tabella storica non omogenea dei 6 modelli (Test Period, Prevalenza = 0.201, LEAD = +3 giorni)

| Modello | F1@0.5 | Precision | Recall | ROC-AUC | PR-AUC | Tempo Addestramento |
|---|---|---|---|---|---|---|
| 👑 **PyTorch LSTM Classifier** | **0.469** | **0.318** | **0.887** | **0.804** | **0.500** | **38.1s** |
| ⚡ **PyTorch 1D-CNN Classifier** | **0.451** | **0.299** | **0.918** | **0.802** | **0.490** | **13.5s** |
| 📊 **Logistic Regression** | 0.127 | 0.596 | 0.071 | 0.795 | 0.461 | 17.5s |
| ⚡ **SVM (RBF Kernel)** | 0.009 | 0.332 | 0.004 | 0.760 | 0.400 | 578.7s |
| 🌲 **Decision Tree (depth=10)** | 0.452 | 0.326 | 0.740 | 0.711 | 0.398 | 10.0s |
| 🌳 **Random Forest (100 trees)** | 0.007 | 0.418 | 0.004 | 0.735 | 0.379 | 3.6s |

---

## Visualizzazione Interattiva

L'interfaccia [`src/visualization/map_visualization.html`](src/visualization/map_visualization.html) offre una visualizzazione spazio-temporale:
- **Vista Sinottica Europea**: Mappa del geopotenziale $Z_{500}$ a $0.25^\circ$ per osservare l'Anticiclone Africano.
- **Vista Localizzata Capitanata**: Griglia a $0.1^\circ$ con temperature $T_{max}$ e stato delle allerte canicola.
- **Player Temporale**: Animazione giorno per giorno con grafici e statistiche.

![Mappa Sinottica Europa Z500](results/figures/early_warning/z500_europe_synoptic_map.png)
![Trend 75 Anni Capitanata](results/figures/early_warning/capitanata_75y_temp_trend.png)

---

## Come eseguire

```bash
# 1) Attivazione ambiente e installazione dipendenze
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Esecuzione test
python -m unittest discover tests

# 3) Addestramento e confronto modelli (Locale o Cluster)
python src/training/train_capitanata_models.py --data data/era5land_capitanata_1950_2024.nc --epochs 15

# 4) Esecuzione Job SLURM su Cluster
sbatch scripts/slurm/train_models_cluster.sbatch
```
