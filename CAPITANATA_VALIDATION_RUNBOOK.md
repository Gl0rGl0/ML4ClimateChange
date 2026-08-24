# Runbook: validazione omogenea Capitanata

> **Protocollo completato:** il risultato finale del full tuning del 24 agosto
> 2026, inclusi tutte le 19 configurazioni, protocollo, log, soglie, metriche,
> bootstrap e interpretazione, e' in
> [`results/capitanata_full_tuning_20260824_103fbaf/`](results/capitanata_full_tuning_20260824_103fbaf/).
> Il run del
> [23 agosto](results/capitanata_homogeneous_20260823_eebc9d9/) e' conservato
> come pilot del passaggio reduced-to-full.

Questo runbook descrive esclusivamente l'esperimento approvato. Non introduce
feature o modelli ulteriori: ResNet/"modello 8" resta escluso; SVM viene eseguita
soltanto nel benchmark ridotto da 50.000 campioni.

## Protocollo bloccato

- Target: variante CTX90pct presente nella repository, cioe' `Tmax > P90` per
  almeno tre giorni consecutivi. Il P90 e' calcolato soltanto sul train con una
  finestra climatologica di 31 giorni (`radius=15`).
- Input: sette giorni, dieci feature per giorno (`70` colonne), target a `+3`
  giorni dall'ultima osservazione.
- Feature comuni: `tmax`, `tmin`, `tmean`, escursione termica, anomalie di Tmax e
  Tmean, margine dalla soglia, anomalia Z500, seno e coseno del giorno dell'anno.
- Split: train `1950-2010`, validation `2011-2017`, test `2018-2024`.
- Selezione iperparametri: PR-AUC sulla sola validation.
- Selezione soglia: massimo F1 sulla sola validation, separatamente per modello.
- Test: letto soltanto dopo la selezione della configurazione e della soglia.
- Seed: `42`.

## Esperimenti e interpretazione

Il benchmark `reduced` usa le stesse 50.000 righe di train, stratificate per anno
e classe, per tutti e sette i modelli: Logistic Regression, Decision Tree, Random
Forest, SVM RBF, LSTM, 1D-CNN e BiLSTM + Attention. Serve per il confronto a
parita' esatta di dati ed e' secondario.

Il run `full` riusa gli iperparametri scelti dal benchmark ridotto e addestra sui
circa 11,4 milioni di righe disponibili. Include gli stessi modelli tranne SVM.
Il suo vincitore, scelto per PR-AUC di validation, e' valido per quello snapshot
pilot; il risultato finale corrente e' il successivo `full_tuning`. Non si deve
confrontare direttamente la SVM ridotta con i modelli full.

### Full tuning completato il 24 agosto 2026

Il pilot ha mostrato che gli iperparametri deep scelti su 50.000 righe non si
trasferiscono necessariamente al train completo: tutte le reti full avevano avuto
la migliore validation alla prima epoca. L'esperimento `full_tuning` ha quindi
provato direttamente sugli 11,4 milioni di esempi le stesse griglie gia'
dichiarate in `TUNING_GRIDS`, senza aggiungere modelli, feature o configurazioni
guidate dal test.

- Modelli: i sei modelli full; SVM resta esclusa.
- Griglia: 3 LogReg, 6 Decision Tree, 4 Random Forest, 2 LSTM, 2 CNN e 2 BiLSTM.
- Tuning, early stopping, soglia e vincitore: sola validation `2011-2017`.
- Test `2018-2024`: metriche finali soltanto, mai criterio di selezione.
- Output: directory nuova; il pilot e i suoi artefatti non vengono sovrascritti.

Il test del pilot era gia' stato osservato. Per questo griglia e criterio sono
stati congelati nel commit precedente al submit e la run non e' stata modificata
in risposta a quei risultati.

Il job CPU `1953` ha terminato tutte le 19 configurazioni in `7h09m41s`, con
picco di circa `33,2 GiB` e exit status `0`. La 1D-CNN e' il vincitore ufficiale
per PR-AUC di validation (`0,34013`); sul test la Logistic Regression ottiene
PR-AUC maggiore (`0,39773` contro `0,37219`). La run e' conclusa e non deve essere
seguita da un ulteriore tuning sullo stesso test. Numeri e limiti completi sono
nello snapshot canonico indicato sopra.

Da una nuova directory di run che contenga `src/` e un `prepared/` valido:

```bash
export ML4CC_GIT_REVISION=<commit-locale>
bash "$RUN_ROOT/src/code/heatwave/submit_capitanata_full_tuning_cpu.sh" \
  "$RUN_ROOT" frozen_grid
```

Entrambe le tabelle riportano risultati annuali e JJA, soglia scelta e soglia
fissa 0.5, ROC-AUC, PR-AUC, F1, precision, recall, Brier e Brier Skill Score. Sono
incluse le baseline persistence, climatologia e majority. Il run full produce
anche reliability e 1.000 bootstrap a blocchi per anno per il vincitore.

## Catena SLURM

I quattro job sono collegati con `afterok`:

1. `capitanata_gpu_check.sbatch`: verifica su un nodo T4 che PyTorch abbia il
   supporto CUDA ed esegue un'operazione minima sulla GPU;
2. `capitanata_prepare.sbatch`: calcolo target/feature e materializzazione di
   train ridotto, train completo, validation e test comuni;
3. `capitanata_reduced.sbatch`: tuning e confronto dei sette modelli;
4. `capitanata_full.sbatch`: sei modelli sul train completo, usando il JSON del
   punto 3.

La directory del run deve essere una nuova sottodirectory di
`/home/dlstudenti/mldm/cesari/ml4climate/runs/`. Lo script di submit rifiuta
qualunque altro percorso, per evitare scritture nelle aree degli altri gruppi.

Esempio dal cluster, dopo aver copiato il codice in `$RUN_ROOT/src`:

```bash
export ML4CC_GIT_REVISION=<commit-locale>
bash "$RUN_ROOT/src/code/heatwave/submit_capitanata_validation.sh" \
  "$RUN_ROOT" \
  /home/dlstudenti/mldm/cesari/ml4climate/data/era5land_capitanata_1950_2024.nc
```

Stime prudenti, al netto della coda: preparazione `0,5-1,5 h`, reduced `4-10 h`,
full con bootstrap `8-24 h`. Il totale seriale e' quindi circa `14-36 h`; SVM e
Random Forest sono le componenti meno prevedibili. I limiti richiesti sono 2,
18 e 36 ore, tutti entro il limite di due giorni della partizione `batch`.

### Fallback CPU quando la T4 non e' disponibile

La variante CPU non cambia dati, modelli, griglie o criteri di selezione; cambia
soltanto l'hardware. Va usata quando un job altrui detiene l'unica T4 oltre la
scadenza del progetto:

```bash
export ML4CC_GIT_REVISION=<commit-locale>
bash "$RUN_ROOT/src/code/heatwave/submit_capitanata_validation_cpu.sh" \
  "$RUN_ROOT" \
  /home/dlstudenti/mldm/cesari/ml4climate/data/era5land_capitanata_1950_2024.nc
```

Richiede 40 CPU e 64 GB. La stima prudente seriale e' `24-70 h`, con limiti di
2 ore per prepare, 20 ore per reduced e 47 ore e 30 minuti per full. Gli output
restano negli stessi percorsi e riportano host, versioni e job ID nei metadati.

Se il reduced fallisce dopo il completamento di `prepared/`, gli artefatti del
fallimento vanno conservati e il retry deve scrivere in directory nuove:

```bash
export ML4CC_GIT_REVISION=<commit-locale>
bash "$RUN_ROOT/src/code/heatwave/submit_capitanata_retry_cpu.sh" \
  "$RUN_ROOT" svm_serial
```

La calibrazione SVM usa intenzionalmente `n_jobs=1`: sul nodo del corso i pool
`loky` hanno prodotto errori sui semafori POSIX. Random Forest continua invece a
usare tutti e soltanto i core assegnati da SLURM.

## Controlli e artefatti

Prima del submit eseguire:

```bash
python -m unittest discover -s tests -v
python -m py_compile prepare_capitanata_benchmark.py run_capitanata_benchmark.py
```

Monitoraggio read-only:

```bash
squeue -j <prepare>,<reduced>,<full> -o '%.18i %.16j %.2t %.10M %.20R'
tail -n 80 "$RUN_ROOT/logs/<stadio>_<job>.log"
```

Gli artefatti principali sono:

- `prepared/data_protocol.json`: hash del dataset, date, conteggi, prevalenze e
  protocollo;
- `prepared/sample_row_ids.npy`: identita' esatta delle 50.000 righe;
- `results/*/validation_tuning.csv`: tutte le configurazioni provate;
- `results/*/selected_hyperparameters.json` e `selected_thresholds.json`;
- `results/*/model_comparison_*.csv`, `metrics.csv` e `winner.json`;
- modelli, scaler, score validation/test, storie delle reti e metadati del job;
- nel full, `winner_bootstrap_ci.json` e reliability CSV/PNG.

I numeri non vanno copiati nel paper finche' `run_metadata.json` non riporta
`status: completed` e non sono stati controllati log, conteggi, hash e tabelle.
