# Run omogeneo Capitanata del 23 agosto 2026

## Stato e ruolo di questo snapshot

Questo snapshot versiona gli artefatti leggeri del primo confronto omogeneo eseguito
sul cluster UNIBS. Entrambi i benchmark sono terminati con `status: completed` ed
exit status `0`.

Il run e' valido per il protocollo a due stadi definito in
[`CAPITANATA_VALIDATION_RUNBOOK.md`](../../CAPITANATA_VALIDATION_RUNBOOK.md): tuning
su 50.000 righe comuni e successivo training completo con gli iperparametri scelti
nel reduced. Non e' pero' il risultato finale del progetto: il 24 agosto e' stato
approvato un secondo benchmark con tuning direttamente sul train completo. Questo
run resta il pilot riproducibile che ha motivato quella decisione.

I vecchi confronti presenti in [`RESULTS.md`](../../RESULTS.md) appartengono a
protocolli diversi e non devono essere combinati con queste tabelle.

## Identita' dell'esecuzione

| Campo | Valore |
|---|---|
| Directory cluster | `/home/dlstudenti/mldm/cesari/ml4climate/runs/capitanata_homogeneous_20260823_eebc9d9` |
| Commit preparazione | `eebc9d956a2301ec6453ad77849b0087d7f7e71a` |
| Commit benchmark/retry | `c057710509a753abe8eaf1b0aa7d1872f9c875a1` |
| Dataset SHA-256 | `61b641da4b43e2b389cd506a9104ce7e8916d060e1cdd51cdc1619ca32e3aeeb` |
| Host | `corso-informatica-t4` |
| Hardware effettivo | 40 CPU, 64 GB richiesti; PyTorch `2.13.0+cpu`, nessuna GPU |
| Seed | `42` |

La directory `full_svm_serial` sul cluster prende il nome dal suffisso del retry:
il benchmark full non contiene SVM.

## Protocollo dati bloccato

- Caso di studio: 513 celle terrestri della Capitanata nel box
  `[40.0, 43.0] N x [14.0, 17.5] E`.
- Target: variante `CTX90pct`, cioe' `Tmax > P90` per almeno tre giorni
  consecutivi. Il P90 e' calcolato solo sul train con finestra mobile di 31
  giorni (`+/-15`). Non e' l'implementazione letterale dello standard pubblicato
  da Perkins e Alexander.
- Input: sette giorni per dieci feature, appiattiti in 70 colonne; previsione a
  `+3` giorni dall'ultima osservazione.
- Split temporali: train `1950-2010`, validation `2011-2017`, test `2018-2024`.
- Selezione di configurazione e modello: PR-AUC sulla validation.
- Selezione della soglia: massimo F1 sulla validation, separatamente per modello.
- Test: usato per le metriche dopo la selezione.

Il file [`protocol/data_protocol.json`](protocol/data_protocol.json) contiene il
protocollo completo e l'hash del dataset. Il file binario
[`protocol/sample_row_ids.npy`](protocol/sample_row_ids.npy) identifica esattamente
le 50.000 righe del benchmark reduced.

| Split | Righe cella-giorno | Positivi | Prevalenza |
|---|---:|---:|---:|
| Train | 11.425.023 | 540.725 | 0,04733 |
| Validation | 1.311.741 | 140.681 | 0,10725 |
| Test | 1.311.741 | 194.369 | 0,14818 |

Il forte aumento di prevalenza e' un cambiamento temporale reale nei dati e rende
necessario privilegiare PR-AUC rispetto all'accuracy. La valutazione misura la
generalizzazione temporale sulle stesse celle, non la generalizzazione a territori
mai osservati; le metriche sono per cella-giorno, non per evento indipendente.

## Cronologia SLURM

| Job | Stadio | Esito | Tempo |
|---:|---|---|---:|
| 1947 | Preparazione comune | completato | `1m04s` |
| 1948 | Primo reduced CPU | fallito durante SVM | `57m57s` |
| 1949 | Full dipendente dal primo reduced | cancellato | non avviato |
| 1950 | Retry reduced, SVM seriale | completato | `2h39m39s` |
| 1951 | Full CPU | completato | `2h14m23s` |

Il job 1948 ha perso i worker `loky` di `CalibratedClassifierCV` per errori sui
semafori POSIX. Il commit `c057710` ha impostato `n_jobs=1` soltanto per la
calibrazione SVM; Random Forest ha continuato a usare i 40 core assegnati. Gli
artefatti parziali sono stati preservati sul cluster e il retry ha scritto in
directory nuove. Il log dell'errore e i log dei job riusciti sono in [`logs/`](logs/).

I molti warning `All-NaN slice encountered` nel log di preparazione sono emessi
mentre la climatologia viene calcolata anche sulle celle marine. La pipeline applica
poi la maschera terrestre e rifiuta qualsiasi feature finale non finita; la
preparazione ha superato questi controlli su 513 celle.

## Benchmark reduced: 50.000 righe comuni

Il reduced confronta sette modelli sullo stesso campione stratificato. I valori di
test servono alla descrizione del run; il vincitore e gli iperparametri sono scelti
esclusivamente sulla validation.

| Modello | PR-AUC val | Soglia val | PR-AUC test | F1 test | ROC-AUC test | BSS test |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,31597 | 0,73986 | 0,39323 | 0,45653 | 0,79598 | -0,83845 |
| Decision Tree | 0,26154 | 0,76503 | 0,32342 | 0,42544 | 0,76993 | -0,87478 |
| Random Forest | 0,30872 | 0,42820 | 0,38840 | 0,44742 | 0,79253 | +0,02067 |
| SVM RBF | 0,31707 | 0,11895 | 0,33978 | 0,41027 | 0,76254 | +0,13901 |
| LSTM | 0,32592 | 0,75473 | 0,40606 | **0,46023** | **0,80044** | -0,84517 |
| 1D-CNN | 0,30840 | 0,75102 | 0,38233 | 0,43682 | 0,78380 | -0,98705 |
| **BiLSTM + Attention** | **0,34021** | 0,76671 | **0,41462** | 0,45881 | 0,79935 | -0,91815 |

La BiLSTM + Attention e' il vincitore reduced, ma non e' un vincitore ufficiale
full. SVM supera Logistic Regression sulla validation di appena `0,00110`, peggiora
nettamente sul test e domina il tempo totale: circa 95 minuti per le due
configurazioni, oltre all'inferenza finale. Il suo rapporto costo/prestazioni non
giustifica l'esecuzione su 11,4 milioni di righe.

Le griglie complete, i tempi e le epoche selezionate sono in
[`reduced/validation_tuning.csv`](reduced/validation_tuning.csv); metriche annuali,
JJA e a soglia fissa `0.5` sono in [`reduced/metrics.csv`](reduced/metrics.csv).

## Benchmark full del protocollo a due stadi

Il full addestra sei modelli sugli 11.425.023 esempi usando una sola configurazione
per modello, scelta nel reduced. SVM e' esclusa per scalabilita'.

| Modello | PR-AUC val | Soglia val | PR-AUC test | F1 test | ROC-AUC test | BSS test |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,31419 | 0,72862 | 0,39781 | **0,45722** | **0,79883** | -0,88279 |
| Decision Tree | 0,27145 | 0,77191 | 0,33416 | 0,44827 | 0,77880 | -0,87646 |
| Random Forest | 0,29300 | 0,17285 | 0,31570 | 0,38119 | 0,73973 | **+0,14909** |
| LSTM | 0,28035 | 0,69016 | 0,35145 | 0,40571 | 0,76475 | -0,77341 |
| **1D-CNN** | **0,32943** | 0,77697 | **0,40682** | 0,44215 | 0,78508 | -0,88016 |
| BiLSTM + Attention | 0,28705 | 0,68769 | 0,32157 | 0,38731 | 0,74756 | -0,67141 |

La 1D-CNN e' il vincitore ufficiale di questo specifico protocollo perche' ha la
PR-AUC di validation maggiore. Sul test mantiene la PR-AUC maggiore fra i modelli
full, mentre Logistic Regression ha F1 e ROC-AUC migliori. Non e' stata calcolata
un'incertezza della differenza CNN-LogReg, quindi non si puo' sostenere che la
differenza sia statisticamente significativa.

Intervalli bootstrap al 95% della sola CNN vincitrice, con 1.000 repliche a blocchi
di anno:

| Metrica | Valore test | IC 95% |
|---|---:|---:|
| PR-AUC | 0,40682 | [0,31013; 0,46747] |
| ROC-AUC | 0,78508 | [0,76128; 0,80819] |
| F1 | 0,44215 | [0,36440; 0,49227] |
| BSS | -0,88016 | [-1,54438; -0,52836] |

### Baseline e calibrazione

Sul test, la baseline di persistenza ottiene PR-AUC `0,31326` e F1 `0,48703`; la
climatologia ottiene PR-AUC `0,18408`. La CNN migliora quindi il ranking rispetto
alle baseline, ma non supera la regola di persistenza sulla F1 alla sua regola
operativa. Questa distinzione deve comparire nella presentazione.

Il BSS della CNN e' nettamente negativo e la reliability curve mostra probabilita'
non calibrate. Il modello puo' essere discusso come classificatore/ranker, ma i suoi
score non devono essere interpretati direttamente come probabilita' affidabili. La
Random Forest e' l'unico modello full con BSS positivo, pur avendo PR-AUC inferiore.

![Reliability diagram del vincitore full](full/winner_reliability.png)

### Perche' e' stato approvato il full tuning

LSTM, CNN e BiLSTM full raggiungono la migliore PR-AUC alla prima epoca e si fermano
dopo la quarta per `patience=3`. Un'epoca full attraversa circa 228 volte gli esempi
di un'epoca reduced: learning rate e capacita' scelti su 50.000 righe non sono
necessariamente trasferibili. Questo non invalida il run, ma rende metodologicamente
preferibile un tuning compatto direttamente sul train completo.

Poiche' le metriche di test di questo pilot sono gia' state osservate, il nuovo run
deve congelare griglie e criterio prima dell'esecuzione e non deve introdurre scelte
guidate dal test. Il test rimane escluso da training, tuning, early stopping, scelta
del vincitore e scelta della soglia.

## Artefatti versionati

- [`protocol/`](protocol/): metadati/hash e identita' del campione reduced;
- [`reduced/`](reduced/): tuning, soglie, metriche, storie deep, vincitore e
  reliability;
- [`full/`](full/): configurazioni applicate, soglie, metriche, bootstrap,
  vincitore e reliability;
- [`logs/`](logs/): preparazione, fallimento preservato, retry e full.

Non sono versionati il NetCDF sorgente, le matrici preparate/scalate, gli score per
riga e i modelli. Occupano diversi gigabyte e restano nella directory del gruppo sul
cluster. I CSV/JSON inclusi sono sufficienti per verificare ogni numero riportato;
dataset, codice e sample row IDs consentono di riprodurre il run.
