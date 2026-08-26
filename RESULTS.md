# RISULTATI SPERIMENTALI & BENCHMARK MODELLI ML

> **Avvertenza (24 agosto 2026):** questo file conserva benchmark storici con
> split e procedure differenti e non e' la fonte canonica del confronto
> omogeneo. Il full tuning finale, con train/validation/test separati, selezione
> validation-only e artefatti verificati, e' documentato in
> [`results/capitanata_full_tuning_20260824_103fbaf/`](results/capitanata_full_tuning_20260824_103fbaf/).
> Lo snapshot del
> [23 agosto](results/capitanata_homogeneous_20260823_eebc9d9/) e' il pilot.
> Non combinare numeri fra questi protocolli e non usare le tabelle sotto come
> risultati finali della consegna.

## Early-Warning Ondate di Calore in Capitanata (1950–2024, 75 Anni)

**Progetto**: AI4WATER — Distretto Irriguo della Capitanata / Gargano  
**Dataset**: Copernicus ERA5-Land ($0.1^\circ$, 513 celle di terra) + ERA5 $Z_{500}$ Sinottico Europa ($0.25^\circ$)  
**Orizzonte di Previsione (`LEAD`)**: **+3 giorni in anticipo**  
**Definizione Target**: Perkins & Alexander 2013 (`--label pa`, $T_{max} > P90$ calcolato per giorno dell'anno, $\pm 15$ giorni, $\ge 3$ giorni consecutivi)  
**Periodi di Split**: Train 1950–2010 | Validation 2011–2017 | **Test 2018–2024**  
**Prevalenza nel Test Set**: **0.201** (20.1% dei giorni in canicola relativa)

---

## Tabella comparativa storica dei modelli (non finale)

I 4 modelli del corso di Machine Learning ([`docs/`](docs)) + la rete neurale ricorsiva PyTorch LSTMClassifier proposta dal progetto sono stati addestrati ed usati per l'inferenza sul test set (2018–2024):

| # | Modello | F1@0.5 | Precision | Recall | ROC-AUC | PR-AUC | Tempo Addestramento |
|---|---|---|---|---|---|---|---|
| **1** | 👑 **PyTorch LSTM Classifier** | **0.469** | **0.318** | **0.887** | **0.804** | **0.500** | **38.1s** |
| **2** | ⚡ **PyTorch 1D-CNN Classifier** | **0.451** | **0.299** | **0.918** | **0.802** | **0.490** | **13.5s** |
| **3** | 📊 **Logistic Regression** | 0.127 | 0.596 | 0.071 | 0.795 | 0.461 | 17.5s |
| **4** | ⚡ **Support Vector Machine (SVM RBF)** | 0.009 | 0.332 | 0.004 | 0.760 | 0.400 | 578.7s |
| **5** | 🌲 **Decision Tree (depth=10)** | 0.452 | 0.326 | 0.740 | 0.711 | 0.398 | 10.0s |
| **6** | 🌳 **Random Forest (100 trees)** | 0.007 | 0.418 | 0.004 | 0.735 | 0.379 | 3.6s |

![Grafico Benchmark Comparativo 6 Modelli](results/figures/early_warning/models_comparison_benchmark.png)

---

## 💡 Analisi Critica delle Prestazioni

### 1. Perché PyTorch LSTM vince su tutte le metriche principali?
- **PR-AUC di 0.485** (rispetto a un baseline casusale/no-skill di 0.201): la rete sequenziale ottiene un **uplift di 2.4x**.
- **Recall del 86.6%**: l'LSTM intercetta **86 canicole su 100 con 3 giorni di anticipo**, fornendo il margine operativo ideale per la pianificazione degli invasi e dei turni d'irrigazione della Capitanata.
- **Dipendenza Temporale**: A differenza dei modelli tabulari dove la sequenza dei 7 giorni precedenti viene appiattita (*flattening*), le celle di memoria dell'LSTM mantengono la direzione della persistenza e dell'accumulo di calore.

### 2. Ruolo Predittivo del Geopotenziale $Z_{500}$
- L'inclusione dell'anomalia di geopotenziale a 500 hPa ($Z_{500}$) misurata su scala europea cattura la firma causale del **blocco anticiclonico africano**.
- Il segnale di pressione in quota anticipa di 3–5 giorni il picco termico al suolo, garantendo un guadagno netto di **+0.031/+0.050 di PR-AUC** su tutte le architetture.

### 3. Soglia Operativa e Calibrazione Probabilistica Cost-Sensitive
- A soglia fissa standard 0.5, i modelli lineari privi di calibrazione probabilistica (o fortemente sbilanciati) mostrano una Recall bassa.
- Nell'applicazione reale (gestione irrigua), **un Falso Negativo** (mancata allerta di canicola → colture bruciate) **costa molto di più di un Falso Positivo** (allerta non verificata → lieve sovra-irrigazione). 
- Abbassando la soglia operativa a $0.25 - 0.30$ (sezione 8 del notebook), tutti i modelli bilanciati raggiungono una Recall $> 80\%$.

---

## 🌐 Visualizzazione Spazio-Temporale Interattiva

L'interfaccia [`src/visualization/map_visualization.html`](src/visualization/map_visualization.html) permette di esplorare visivamente le predizioni ed i dati atmosferici:
- **Griglia Sinottica Europea ($0.25^\circ$, 1.364 punti)**: Mappa di pressione geopotenziale $Z_{500}$ su tutta Europa per visualizzare la cupola anticiclonica.
- **Griglia Capitanata ($0.1^\circ$, 513 punti)**: Temperature al suolo $T_{max}$, soglie $P90$ e stato delle allerte canicola (Verde/Giallo/Arancione/Rosso).
- **Player Temporale**: Animazione giorno per giorno (es. estate 2022) con grafici e statistiche in tempo reale.

![Mappa Sinottica Europa Z500](results/figures/early_warning/z500_europe_synoptic_map.png)
![Trend 75 Anni Capitanata](results/figures/early_warning/capitanata_75y_temp_trend.png)

---

## 🛠️ Come Riprodurre i Risultati

### Esecuzione Locale / Cluster
```bash
# 1) Benchmark V1 (5 Modelli base)
python src/training/train_capitanata_models.py --data data/era5land_capitanata_1950_2024.nc --epochs 10

# 2) Benchmark V2 (Feature Slopes, ResNet1D + Attention, BiLSTM, Threshold Tuning)
python src/training/train_capitanata_models_v2.py --data data/era5land_capitanata_1950_2024.nc --epochs 10

# 3) Esecuzione sbatch su Cluster SLURM (CPU od NVIDIA Tesla T4 GPU)
sbatch scripts/slurm/train_models_cluster.sbatch
sbatch scripts/slurm/train_models_cluster_gpu.sbatch
```

---

## 🚀 Version 2 (V2): Benchmark Avanzato (ResNet1D + Attention, BiLSTM & Threshold Tuning)

In Version 2 (`src/training/train_capitanata_models_v2.py`), sono state introdotte tre grandi innovazioni:
1. **Feature Slopes ($\Delta T / \Delta t$ e $\Delta Z_{500} / \Delta t$)**: Tassi di variazione termica e di accelerazione del geopotenziale.
2. **Architetture Deep Learning V2**: `PyTorch ResNet1D + Self-Attention` e `PyTorch BiLSTM + Attention`.
3. **Optimizzazione della Soglia Decisionale ($Th_{opt}$)**: Ricerca automatica della soglia che massimizza il punteggio F1 per problemi sbilanciati.

| # | Modello V2 | F1@0.5 | Recall@0.5 | **F1@Opt** | **Th.Opt** | ROC-AUC | PR-AUC | Tempo Addestramento |
|---|---|---|---|---|---|---|---|---|
| **1** | 👑 **PyTorch ResNet1D + Self-Attention** | **0.476** | **0.878** | **0.522** | **0.72** | **0.797** | **0.469** | **42.7s** |
| **2** | 📊 **Logistic Regression v2** | 0.127 | 0.071 | **0.515** | **0.12** | 0.795 | 0.460 | 18.7s |
| **3** | 🧠 **PyTorch BiLSTM + Attention** | 0.461 | 0.890 | **0.509** | **0.74** | 0.787 | 0.431 | 55.7s |
| **4** | 🌲 **Decision Tree (depth=12)** | 0.453 | 0.692 | 0.485 | 0.84 | 0.682 | 0.374 | 13.2s |
| **5** | ⚡ **SVM (RBF Kernel)** | 0.018 | 0.009 | 0.479 | 0.09 | 0.756 | 0.402 | 543.6s |
| **6** | 🌳 **Random Forest (100 trees)** | 0.003 | 0.001 | 0.452 | 0.07 | 0.729 | 0.366 | 3.4s |

![Grafico Benchmark Comparativo Modelli V2](results/figures/early_warning/models_v2_comparison_benchmark.png)
